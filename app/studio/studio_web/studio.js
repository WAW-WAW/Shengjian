"use strict";

const $ = (id) => document.getElementById(id);
const RATE = 24000;
const MAX_FILE = 20 * 1024 * 1024;
let state = null, connected = false, chosen = null, importing = false, importedFile = null;
let selectedFileGeneration=null, browserGeneration=0, fileReader=null;
let lastErasedGeneration=null;
let attempt = null, flight = null, savedId = null, speaker = null, context = null, engineAction = false;
let transcriptEdit = null, transcriptWorking = false;
let referenceCheckRevision = 0;
let savingVoice = false, deletingVoice = false, beforeExample = null;
let renameTarget = null, replaceTarget = null, managingData = false;
let recentStorage = null;
let preparationPaused = false;
let storageReadSerial=0, observedJob=null;
const DRAFT_KEY = "voice-studio:draft-v1", VOICE_KEY = "voice-studio:voice-v1";
const pendingStages = new Set(["waiting", "submitting", "submitted"]);
let refPeaks = [], outPeaks = [], refVersion = 0, paintRequested = false;
let refRequest = null, refObjectUrl = null;
let voiceSignature = null, jobSignature = null, exampleSignature = null;
let preparedSignal = null, preparePosting = false;
const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const ms = (v) => Number.isFinite(v) ? Math.round(v).toLocaleString("zh-CN") + " ms" : "—";
const seconds = (v) => Number.isFinite(v) ? v.toFixed(1) + " s" : "—";
const timeCode = (n) => Number.isFinite(n) ? String(Math.floor(n / 60)).padStart(2, "0") + ":" + String(Math.floor(n % 60)).padStart(2, "0") : "--:--";
const engineNames = {unconfigured:"音色试听模式", cold:"模型未启动", loading:"模型加载中", ready:"模型已加载", busy:"模型生成中", error:"模型异常"};
const jobNames = {queued:"已排队", running:"正在合成", done:"已完成", error:"合成失败", cancelling:"正在取消", cancelled:"已取消", interrupted:"上次合成中断"};
const stageNames = {waiting_model:"等待模型就绪",preparing_reference:"准备参考音色",waiting_pcm:"等待第一段声音",streaming:"正在生成并传送声音"};
const terminal = new Set(["done","error","cancelled","interrupted"]);
const modeNames = {auto:"自动",raw:"原始",quality:"高质量"};
let cancellingJob = null;
const audioStarts = new WeakMap();
const motion = typeof createStudioMotion === "function" ? createStudioMotion($("resonanceMotion"), {
  readEnvelope: referenceEnvelope,
  envelopeFor(audio) {
    if (audio === $("refAudio")) return refPeaks;
    if (attempt?.id && outPeaks.length && audio.currentSrc === location.origin+"/api/jobs/"+attempt.id+"/wav" &&
        speaker?.run === attempt && speaker.envelopeComplete) return outPeaks;
    return null;
  },
  streamSignal() {
    if (!speaker || !ownsPlayer(speaker) || !speaker.enabled || context?.state !== "running") return null;
    const time=context.currentTime;
    for (const node of speaker.nodes) {
      const start=audioStarts.get(node);
      if (start === undefined) continue;
      if (time < start) return {time,level:0};
      const samples=node.buffer.getChannelData(0), offset=Math.floor((time-start)*RATE);
      if (offset>=samples.length) continue;
      const end=Math.min(samples.length,offset+240);
      let peak=0;
      for (let i=offset;i<end;i+=4) peak=Math.max(peak,Math.abs(samples[i]));
      return {time:time-speaker.firstStart,level:peak};
    }
    return null;
  }
}) : null;

function sameOrigin(url) {
  const parsed = new URL(url, location.href);
  if (!url || parsed.origin !== location.origin || !["http:", "https:"].includes(parsed.protocol)) throw Error("音频地址不属于本机工作台");
  return parsed.href;
}
function notify(message, level="error") {
  $("notice").dataset.level=level;
  $("notice").textContent = message || "";
  $("notice").hidden = !message;
}
function element(tag, text, className) {
  const item = document.createElement(tag);
  if (text != null) item.textContent = text;
  if (className) item.className = className;
  return item;
}
function setText(id, text) {
  const target = $(id);
  if (target.textContent !== text) target.textContent = text;
}
function readLocal(key) {
  try { return localStorage.getItem(key); } catch { return null; }
}
function writeLocal(key, value) {
  try {
    localStorage.setItem(key, value);
    return true;
  } catch { return false; }
}
function confirmation(title, summary, button) {
  const dialog = $("confirmDialog");
  if (dialog.open) return Promise.resolve(false);
  setText("confirmTitle", title);
  setText("confirmSummary", summary);
  setText("confirmAccept", button);
  dialog.returnValue = "cancel";
  return new Promise(resolve => {
    dialog.addEventListener("close", () => resolve(dialog.returnValue === "confirm"), {once:true});
    dialog.showModal();
    $("confirmCancel").focus();
  });
}
async function api(url, data, timeout = 6000, method = data === undefined ? "GET" : "POST") {
  const options = data === undefined ? {method} : {method, headers:{"Content-Type":"application/json"}, body:JSON.stringify(data)};
  if (url==="/api/state" && method==="GET" && (!document.hidden || livePlayer() ||
      [...document.querySelectorAll("audio")].some(audio=>!audio.paused && !audio.ended))) {
    options.headers = {"X-Shengjian-Workspace":"active"};
  }
  const res = await fetch(url, {...options, cache:"no-store", signal:AbortSignal.timeout(timeout)});
  const type = res.headers.get("Content-Type") || "";
  const body = type.includes("json") ? await res.json() : null;
  if (!res.ok) {
    const error = Error(body?.error || body?.message || "本地服务返回 " + res.status);
    error.status = res.status;
    throw error;
  }
  if (body === null) throw Error("本地服务没有返回可读的状态");
  return body;
}

function paint(canvas, peaks, color, centerColor) {
  const width = Math.round(canvas.getBoundingClientRect().width);
  const height = Math.round(canvas.getBoundingClientRect().height);
  if (!width || !height) return;
  const dpi = Math.min(window.devicePixelRatio || 1, 2);
  if (canvas.width !== Math.round(width*dpi) || canvas.height !== Math.round(height*dpi)) {
    canvas.width = Math.round(width*dpi); canvas.height = Math.round(height*dpi);
  }
  const g = canvas.getContext("2d");
  if (!g) return;
  g.setTransform(dpi,0,0,dpi,0,0);
  g.clearRect(0,0,width,height);
  g.fillStyle = centerColor; g.fillRect(0,height/2,width,1);
  if (!peaks.length) return;
  g.fillStyle = color;
  const bars = Math.min(Math.floor(width/3), peaks.length);
  for (let i=0;i<bars;i++) {
    const start=Math.floor(i*peaks.length/bars), end=Math.max(start+1, Math.floor((i+1)*peaks.length/bars));
    let amp = 0;
    for (let j=start;j<end;j++) amp = Math.max(amp,peaks[j]);
    const bar = Math.max(1,Math.min(1,Math.sqrt(amp))*height*.91);
    g.fillRect(i*width/bars,(height-bar)/2,Math.max(1,width/bars-1.1),bar);
  }
}
function repaint() {
  if (paintRequested) return;
  paintRequested = true;
  requestAnimationFrame(() => {
    paintRequested = false;
    const palette = getComputedStyle(document.documentElement);
    const baseline = palette.getPropertyValue("--wave-baseline").trim();
    paint($("refWave"),refPeaks,palette.getPropertyValue("--wave-ref").trim(),baseline);
    paint($("outWave"),outPeaks,palette.getPropertyValue("--wave-out").trim(),baseline);
  });
}
window.addEventListener("resize",repaint);
window.addEventListener("studioappearancechange",repaint);

function livePlayer() {
  return speaker && ownsPlayer(speaker) && speaker.enabled && (!speaker.ended || speaker.nodes.size > 0);
}
function updateStop() {
  const inProgress = attempt && pendingStages.has(attempt.stage) && !attempt.stopped;
  const playingMedia = Array.from(document.querySelectorAll("audio")).some(audio => !audio.paused);
  const waiting = attempt?.stage === "waiting";
  $("stopAudio").disabled = !(inProgress || livePlayer() || playingMedia);
  $("stopAudio").title = waiting ? "取消本页尚未提交的合成" : "静音试听，已提交的合成继续保存";
  setText("stopAudio", waiting ? "■ 取消等待" : "■ 停止试听");
}
function clearSpeaker(player = speaker) {
  if (!player) return;
  player.enabled = false;
  player.cancelWait();
  player.controller.abort();
  for (const node of player.nodes) {
    try { node.stop(); } catch {}
    node.disconnect();
  }
  player.nodes.clear();
  motion?.wake();
}
function silence() {
  clearSpeaker();
  for (const audio of document.querySelectorAll("audio")) if (!audio.paused) audio.pause();
}
function bindAudio(audio) {
  motion?.bind(audio);
  audio.defaultPlaybackRate = 1;
  audio.playbackRate = 1;
  audio.setAttribute("controlslist","noplaybackrate");
  audio.addEventListener("ratechange",() => { if (audio.playbackRate !== 1) audio.playbackRate=1; });
  audio.addEventListener("play",() => {
    if (audio.paused || !audio.isConnected) return;
    const wasStreaming = livePlayer();
    clearSpeaker();
    if (wasStreaming) setText("playStatus", attempt?.stage==="waiting" ?
      "已切换到录音回放。下一条合成完成后可手动播放。" : "已切换到录音回放。正在合成的成品会继续保存。");
    for (const other of document.querySelectorAll("audio")) if (other !== audio) other.pause();
    updateStop();
  });
  for (const event of ["pause", "ended"]) audio.addEventListener(event, updateStop);
}
function stopPreview() {
  stopSegment();
  silence();
  if (attempt?.stage === "waiting") {
    attempt.stage = "cancelled";
    setJobStatus("已取消等待");
    setText("playStatus", "这条合成尚未提交。");
  } else if (attempt && pendingStages.has(attempt.stage) && !attempt.stopped) {
    attempt.stopped = true;
    setText("playStatus", "试听已停止。本条继续生成并保存，可以提交下一条。");
  } else {
    setText("playStatus", savedId ? "试听已停止，可从头播放成品。" : "试听已停止。");
  }
  updateButtons();
}
$("stopAudio").addEventListener("click",stopPreview);
bindAudio($("refAudio")); bindAudio($("resultAudio"));
$("replayAudio").addEventListener("click", async () => {
  stopSegment();
  const audio = $("resultAudio"), run = attempt, id = savedId;
  if (!id) return;
  try {
    audio.currentTime = 0;
    await audio.play();
  } catch (error) {
    if (attempt===run && savedId===id && error.name!=="AbortError") {
      notify("成品无法在播放器中打开，请试试保存 WAV。");
    }
  }
});

// The library accepts uncompressed PCM WAV. Sample a bounded number of points
// per column so a long low-rate recording does not require a decoded audio buffer.
function referenceEnvelope(bytes) {
  const view = new DataView(bytes);
  const tag = (at) => String.fromCharCode(...new Uint8Array(bytes, at, 4));
  if (bytes.byteLength < 44 || tag(0) !== "RIFF" || tag(8) !== "WAVE") return [];
  let blockAlign = 0, bitDepth = 0, format = 0;
  for (let at = 12; at + 8 <= bytes.byteLength;) {
    const size = view.getUint32(at + 4, true);
    const begin = at + 8;
    if (size > bytes.byteLength - begin) break;
    const chunk = tag(at);
    if (chunk === "fmt " && size >= 16) {
      format = view.getUint16(begin, true);
      blockAlign = view.getUint16(begin + 12, true);
      bitDepth = view.getUint16(begin + 14, true);
      if (format === 65534 && size >= 40) format = view.getUint16(begin + 24, true);
    }
    if (chunk === "data" && format === 1 && [8,16,24,32].includes(bitDepth) && blockAlign >= bitDepth/8) {
      const frames = Math.floor(size / blockAlign);
      const cols = Math.min(360, frames), envelope = [];
      for (let col = 0; col < cols; col++) {
        const from = Math.floor(col * frames/cols), to = Math.floor((col+1)*frames/cols);
        const stride = Math.max(1, Math.ceil((to-from)/96));
        let peak = 0;
        for (let i = from; i < to; i += stride) {
          // The reference may carry speech only on its second channel.
          const first=begin+i*blockAlign, strideBytes=bitDepth/8;
          const channels=Math.min(2,Math.floor(blockAlign/strideBytes));
          for (let ch=0;ch<channels;ch++) {
            const pos=first+ch*strideBytes;
            let value;
            if (bitDepth === 8) value = (view.getUint8(pos)-128)/128;
            else if (bitDepth === 16) value = view.getInt16(pos,true)/32768;
            else if (bitDepth === 24) {
              const signed = (view.getUint16(pos,true) << 8) | (view.getUint8(pos+2) << 24);
              value = signed / 2147483648;
            } else value = view.getInt32(pos,true)/2147483648;
            peak = Math.max(peak, Math.abs(value));
          }
        }
        envelope.push(peak);
      }
      return envelope;
    }
    at = begin + size + (size % 2);
  }
  return [];
}

async function showReference() {
  const version = ++refVersion;
  const audio = $("refAudio");
  audio.pause();
  refRequest?.abort();
  if (refObjectUrl) { URL.revokeObjectURL(refObjectUrl); refObjectUrl=null; }
  audio.removeAttribute("src"); audio.load();
  refPeaks = []; repaint();
  $("refPlay").disabled = true;
  $("refRetry").hidden = true;
  $("savedTranscript").textContent = chosen ? (chosen.transcript || "留空，合成时自动识别") : "—";
  if (transcriptEdit && (transcriptEdit.id!==chosen?.id || transcriptEdit.revision!==chosen.revision ||
      transcriptEdit.previous_transcript!==chosen.transcript)) closeTranscript();
  const info=chosen?.reference_info;
  const trimmed=info?.trailing_zero_frames_removed;
  const processing = trimmed ? "已裁掉 "+(trimmed/info.sample_rate).toFixed(2)+" 秒数字零尾。" : "保留原音。";
  setText("referenceInfo",info ? [modeNames[info.mode], info.used_seconds.toFixed(1)+" 秒", processing, ...info.notes].join(" · ") : "");
  $("refTime").textContent = chosen ? "参考录音" : "导入 WAV 后可试听";
  if (!chosen) return;
  $("refTime").textContent = "正在读取参考录音…";
  const url = sameOrigin(chosen.url);
  refRequest = new AbortController();
  try {
    const res = await fetch(url,{cache:"no-store",signal:refRequest.signal});
    if (!res.ok) throw Error("参考录音未能读取");
    const bytes = await res.arrayBuffer();
    if (version !== refVersion) return;
    refObjectUrl = URL.createObjectURL(new Blob([bytes],{type:"audio/wav"}));
    audio.src = refObjectUrl;
    refPeaks = referenceEnvelope(bytes);
    $("refPlay").disabled = false;
    repaint();
  } catch (error) {
    if (version !== refVersion || error.name === "AbortError") return;
    showReferenceError();
  }
}
function showReferenceError() {
  $("refPlay").disabled = true;
  $("refTime").textContent = "参考录音无法播放";
  $("refRetry").hidden = false;
}
$("refRetry").addEventListener("click", () => showReference().catch(e=>notify(e.message)));
$("refAudio").addEventListener("error", () => {
  if (refObjectUrl && $("refAudio").currentSrc === refObjectUrl) showReferenceError();
});
$("refAudio").addEventListener("timeupdate",() => { const a=$("refAudio"); $("refTime").textContent=timeCode(a.currentTime)+" / "+timeCode(a.duration); });
$("refAudio").addEventListener("loadedmetadata",() => { const a=$("refAudio"); $("refTime").textContent="00:00 / "+timeCode(a.duration); });
for (const evt of ["play","pause","ended"]) $("refAudio").addEventListener(evt,() => {
  const playing = !$("refAudio").paused;
  $("refPlay").textContent = playing ? "Ⅱ" : "▶";
  $("refPlay").setAttribute("aria-label",playing ? "暂停参考音" : "播放参考音");
});
$("refPlay").addEventListener("click",async () => {
  const version=refVersion, run=attempt, audio=$("refAudio");
  try { if (audio.paused) await audio.play(); else audio.pause(); }
  catch(error) {
    if (version===refVersion && attempt===run && error.name!=="AbortError") {
      notify("参考录音未能播放，请重新选择音色。");
    }
  }
});

const referenceStatusText = {
  queued: "等待准备音色",
  preparing: "正在准备音色",
  ready: "音色准备完成",
  error: "合成时准备音色",
  deferred: "本次合成时重新准备音色",
  registered: "已预注册",
};

function prepareSelection(userChoice = false) {
  if (userChoice) preparationPaused=false;
  const id = chosen?.id;
  const preparation = state?.reference_preparation;
  const hasEncoding = preparation && typeof preparation === "object" && !Array.isArray(preparation);
  const hasRegistration = Array.isArray(state?.references_cached);
  const registered = !hasEncoding && hasRegistration && state.references_cached.includes(id);
  const phase = hasEncoding && id ? preparation[id] : registered ? "registered" : "";
  const label = Object.hasOwn(referenceStatusText, phase) ? referenceStatusText[phase] : "";
  if (label) setText("refPrepared", label);
  $("refPrepared").dataset.state = label ? phase : "";
  $("refPrepared").hidden = !label;

  if (userChoice || !id) preparedSignal = null;
  const allowed = state?.engine_name==="Windows 原生 GPU" ? ["ready"] : hasEncoding ? ["cold","loading","ready","busy"] : ["cold","ready"];
  if (preparationPaused || managingData || !connected || !id || chosen.sample_only || chosen.authorized===false || (!hasEncoding && !hasRegistration) ||
      (registered && !userChoice) || !allowed.includes(state.engine)) return;
  const key = JSON.stringify([hasEncoding ? "selected" : state.engine,id,chosen.revision,chosen.transcript]);
  if (preparePosting || preparedSignal === key) return;
  preparedSignal = key;
  preparePosting = true;
  // Serialize selection notices. The server acknowledges queueing before it
  // encodes, and only its latest state snapshot controls the displayed status.
  api("/api/voices/" + encodeURIComponent(id) + "/prepare", {}).catch(() => {}).finally(() => {
    preparePosting = false;
    prepareSelection();
  });
}

function drawVoices(voices) {
  const sig=JSON.stringify(voices);
  if (voiceSignature === sig) return;
  voiceSignature=sig;
  const previous=chosen?.id || readLocal(VOICE_KEY);
  const sel=$("voiceSelect"); sel.replaceChildren();
  const personal = voices.filter(v => !v.sample_only);
  const samples = voices.filter(v => v.sample_only);
  setText("voiceCount",personal.length+" 个已保存");
  for (const [label, items] of [["我的参考声音", personal], ["仅供试听的示例", samples]]) {
    if (!items.length) continue;
    const group=element("optgroup"); group.label=label;
    for (const v of items) {
      const opt=element("option",v.name); opt.value=v.id; group.append(opt);
    }
    sel.append(group);
  }
  if (!voices.length) {
    const empty = element("option","还没有本地音色");
    empty.value = "";
    sel.append(empty);
  }
  sel.size = voices.length ? Math.min(5,voices.length + Number(personal.length>0) + Number(samples.length>0)) : 1;
  sel.disabled=!voices.length;
  sel.value = voices.some(v=>v.id===previous) ? previous : (personal[0]?.id || samples[0]?.id || "");
  chosen=voices.find(v=>v.id===sel.value) || null;
  if (renameTarget !== chosen?.id) closeRename();
  if (chosen?.id!==previous) $("authorizeSavedVoice").checked=false;
  showReference().catch(e=>notify(e.message));
}
$("voiceSelect").addEventListener("change",() => {
  closeRename();
  chosen=state?.voices.find(v=>v.id===$("voiceSelect").value) || null;
  $("authorizeSavedVoice").checked=false;
  if (chosen) writeLocal(VOICE_KEY, chosen.id);
  prepareSelection(true);
  showReference().catch(e=>notify(e.message)); updateButtons();
});
$("authorizeSavedVoice").addEventListener("change",updateButtons);
function closeTranscript() {
  transcriptEdit=null;
  $("transcriptForm").hidden=true;
  $("transcriptInput").value="";
  setText("transcriptStatus","");
}
$("editTranscript").addEventListener("click",()=>{
  if (!chosen || chosen.sample_only || transcriptWorking) return;
  transcriptEdit={id:chosen.id,revision:chosen.revision,previous_transcript:chosen.transcript,
                  library_generation:state.library_generation};
  $("transcriptInput").value=chosen.transcript;
  $("transcriptForm").hidden=false;
  $("transcriptInput").focus();
  updateButtons();
});
$("transcriptCancel").addEventListener("click",()=>{
  closeTranscript();
  updateButtons();
  $("editTranscript").focus();
});
async function changeTranscript(recognize) {
  if (!transcriptEdit || transcriptWorking) return;
  const target=transcriptEdit;
  transcriptWorking=true;
  setText("transcriptStatus",recognize ? "正在本机识别这段录音。首次可能需要加载组件。" : "正在保存…");
  updateButtons();
  try {
    const action=recognize ? "transcribe" : "transcript";
    const body=recognize ? target : {...target,transcript:$("transcriptInput").value};
    const result=await api("/api/voices/"+encodeURIComponent(target.id)+"/"+action,body,recognize ? 300000 : 6000);
    if (transcriptEdit!==target) return;
    if (recognize) {
      $("transcriptInput").value=result.transcript;
      setText("transcriptStatus","已识别。请对照录音修改，确认后保存。");
    } else {
      closeTranscript();
      await refresh();
      notify("已保存参考转写。下次合成会使用它。","ok");
    }
  } catch (error) {
    if (transcriptEdit===target) setText("transcriptStatus",error.message);
  } finally {
    transcriptWorking=false;
    updateButtons();
  }
}
$("transcriptGuess").addEventListener("click",()=>changeTranscript(true));
$("transcriptForm").addEventListener("submit",event=>{
  event.preventDefault();
  changeTranscript(false);
});
function closeRename() {
  renameTarget=null;
  $("renameForm").hidden=true;
  $("renameInput").value="";
}
$("renameVoice").addEventListener("click", () => {
  if (!chosen || chosen.sample_only) return;
  renameTarget=chosen.id;
  $("renameInput").value=chosen.name;
  $("renameForm").hidden=false;
  $("renameInput").focus(); $("renameInput").select();
});
$("renameCancel").addEventListener("click",()=>{closeRename();$("renameVoice").focus();});
$("renameForm").addEventListener("submit", async event => {
  event.preventDefault();
  const id=renameTarget, name=$("renameInput").value.trim(), generation=browserGeneration;
  if (!name || !id || savingVoice) return;
  savingVoice=true; updateButtons();
  try {
    await api("/api/voices/"+encodeURIComponent(id)+"/rename", {name});
    if (generation!==browserGeneration) return;
    closeRename();
    await refresh();
    notify("已保存声音名称。","ok");
  } catch(error) { if (generation===browserGeneration) notify(error.message); }
  finally {if (generation===browserGeneration) {savingVoice=false;updateButtons();}}
});
$("deleteVoice").addEventListener("click",async()=>{
  const selected=chosen, generation=browserGeneration;
  if (!selected || deletingVoice) return;
  const approved = await confirmation("删除这个声音？",`将删除「${selected.name}」在声间保存的参考录音和转写。已生成或导出的 WAV 会保留。`,"删除声音");
  if (!approved || generation!==browserGeneration || chosen?.id!==selected.id) return;
  $("refAudio").pause();
  refRequest?.abort();
  deletingVoice=true; updateButtons();
  try {
    await api("/api/voices/"+encodeURIComponent(selected.id),undefined,35000,"DELETE");
    if (generation!==browserGeneration) return;
    voiceSignature=null;
    if (chosen?.id===selected.id) chosen=null;
    if (readLocal(VOICE_KEY)===selected.id) writeLocal(VOICE_KEY,"");
    drawVoices((state?.voices || []).filter(v=>v.id!==selected.id));
    await refresh();
    notify("已删除本机参考录音和转写。已生成的 WAV 保留。","ok");
  } catch(e) {
    if (generation===browserGeneration) {
      if (chosen?.id===selected.id) showReference().catch(()=>{});
      notify(e.message);
    }
  }
  finally { if(generation===browserGeneration) {deletingVoice=false;updateButtons();} }
});
let referencePreviewUrl=null;
const defaultAudioFormats={imports:["wav"],exports:[{id:"wav",label:"WAV"}]};
const filePrompt="选择或拖入音频";
function audioFormats() { return state?.audio_formats || defaultAudioFormats; }
function fileExtension(filename) { return /\.([a-z0-9]+)$/i.exec(filename)?.[1].toLowerCase() || ""; }
function clearImportPreview() {
  const source=$("sourceAudio");
  source.pause();source.removeAttribute("src");source.hidden=true;
  if (referencePreviewUrl) {URL.revokeObjectURL(referencePreviewUrl);referencePreviewUrl=null;}
  $("clipHere").hidden=true;
}
function updateClipFields() {
  $("clipReferenceFields").hidden=!$("clipReference").checked;
  for (const input of [$("clipStart"),$("clipDuration")]) input.disabled=$("clipReferenceFields").hidden;
}
function resetImport() {
  $("importBox").reset(); importedFile=null; selectedFileGeneration=null;
  clearReferenceCheck();
  clearImportPreview();updateClipFields();
  setText("fileName",filePrompt);
  updateReferenceMode();
}
function sourceTab(useImport, replacement=null) {
  if (replaceTarget?.id !== replacement?.id) resetImport();
  replaceTarget=replacement;
  $("nameField").hidden=!!replacement;
  $("replaceHint").hidden=!replacement;
  setText("replaceHint", replacement ? "替换「"+replacement.name+"」的参考录音。请重新确认这段录音的使用权。" : "");
  setText("importTab",replacement ? "替换参考音" : "导入音频");
  setText("saveVoice",replacement ? "替换并保存" : "保存本地音色");
  closeRename();
  importing=useImport; $("chooseBox").hidden=importing; $("importBox").hidden=!importing;
  $("chooseTab").setAttribute("aria-pressed",String(!importing)); $("importTab").setAttribute("aria-pressed",String(importing));
  if (importing) $("refAudio").pause(); else {$("sourceAudio").pause();repaint();}
  updateButtons();
}
$("chooseTab").addEventListener("click",()=>sourceTab(false));
$("importTab").addEventListener("click",()=>sourceTab(true));
$("replaceVoice").addEventListener("click",()=>{ if (chosen && !chosen.sample_only) {sourceTab(true,chosen);$("voiceFile").focus();} });
function chooseFile(file) {
  clearReferenceCheck();
  importedFile=null; selectedFileGeneration=null;
  clearImportPreview();
  if (!file) {setText("fileName",filePrompt);return;}
  if (!connected || !Number.isSafeInteger(state?.library_generation)) {
    $("voiceFile").value="";setText("fileName",filePrompt);
    notify("正在读取声音库状态，请稍后重新选择文件。");return;
  }
  if (!audioFormats().imports.includes(fileExtension(file.name)) || file.size>MAX_FILE || !file.size) {
    $("voiceFile").value=""; setText("fileName",filePrompt);
    notify("请选择受支持且不超过 20 MiB 的参考音频。"); return;
  }
  importedFile=file; selectedFileGeneration=state.library_generation;
  $("fileName").textContent=file.name; $("voiceName").value=file.name.replace(/\.[a-z0-9]+$/i,"").slice(0,200);
  $("clipReference").checked=false;$("clipStart").value="0";updateClipFields();
  referencePreviewUrl=URL.createObjectURL(file);
  $("sourceAudio").src=referencePreviewUrl;$("sourceAudio").hidden=false;
  updateButtons();notify("");
}
$("clipReference").addEventListener("change",updateClipFields);
$("sourceAudio").addEventListener("loadedmetadata",()=>{
  $("clipHere").hidden=!Number.isFinite($("sourceAudio").duration);
  if (!$("clipReferenceOption").hidden && $("sourceAudio").duration>30) {
    $("clipReference").checked=true;$("clipStart").value="";updateClipFields();
    clearReferenceCheck();
    notify("这段录音超过 30 秒。请先试听，再选要作为参考的区间。");
  }
});
$("sourceAudio").addEventListener("error",()=>{
  $("sourceAudio").hidden=true;$("clipHere").hidden=true;
});
$("clipHere").addEventListener("click",()=>{
  $("clipStart").value=String(Math.round($("sourceAudio").currentTime*100)/100);
  clearReferenceCheck();
});
$("voiceFile").addEventListener("change",()=>chooseFile($("voiceFile").files[0]));
for (const e of ["dragenter","dragover"]) $("dropZone").addEventListener(e,evt=>{evt.preventDefault(); $("dropZone").classList.add("drag");});
for (const e of ["dragleave","drop"]) $("dropZone").addEventListener(e,evt=>{evt.preventDefault(); $("dropZone").classList.remove("drag");});
$("dropZone").addEventListener("drop",e=>{ if(e.dataTransfer.files.length){ $("voiceFile").files=e.dataTransfer.files; chooseFile(e.dataTransfer.files[0]); }});
function readBase64(file) {
  return new Promise((resolve,reject) => {
    const reader=new FileReader(); fileReader=reader;
    reader.onload=()=>resolve(String(reader.result).split(",")[1]);
    reader.onerror=()=>reject(Error("参考录音读取失败"));
    reader.onabort=()=>reject(Error("此次录音读取已取消"));
    reader.onloadend=()=>{if (fileReader===reader) fileReader=null;};
    reader.readAsDataURL(file);
  });
}
function updateReferenceMode() {
  const mode=$("referenceMode").value;
  $("tailOption").hidden=mode!=="quality";
  if(mode!=="quality") $("trimQuietEdges").checked=false;
  setText("modeHint", {auto:"保留原音，并提示可能影响克隆的录音情况。",raw:"按原样保存整段录音。",quality:"可移除末尾至少两秒的纯数字静音。保留音色、呼吸和停顿；伴奏与人声仍会一起保留。"}[mode]);
}
$("referenceMode").addEventListener("change",updateReferenceMode);
function clearReferenceCheck() {
  referenceCheckRevision++;
  setText("referenceCheck","");
}
for (const id of ["clipReference","clipStart","clipDuration","referenceMode","trimQuietEdges","hasInterference"]) {
  $(id).addEventListener("input",clearReferenceCheck);
}
function describeReferenceCheck(info) {
  const entries=[info.used_seconds.toFixed(1)+" 秒"];
  const signal=info.signal;
  if (Number.isFinite(signal?.peak_dbfs)) entries.push("峰值 "+signal.peak_dbfs+" dBFS");
  if (Number.isFinite(signal?.rms_dbfs)) entries.push("平均电平 "+signal.rms_dbfs+" dBFS");
  if (signal?.clipping_warning) entries.push("满幅采样约 "+(100*signal.full_scale_fraction).toFixed(2)+"%");
  if (signal?.digital_tail_seconds>=1) entries.push("文件末尾纯静音 "+signal.digital_tail_seconds+" 秒");
  const warnings=info.notes?.length ? "。"+info.notes.join(" ") : "。";
  return entries.join(" · ")+warnings+" 请对照试听判断是否有伴奏或其他说话人。";
}
$("importBox").addEventListener("submit",async event=>{
  event.preventDefault();
  if (savingVoice) return;
  const checking=event.submitter?.id==="checkVoice";
  const revision=referenceCheckRevision;
  const file=importedFile, generation=browserGeneration, expected=selectedFileGeneration;
  if (!file) {notify("请选择参考音频。"); return;}
  const clipping=$("clipReference").checked && !$("clipReferenceOption").hidden;
  const clipStart=$("clipStart").valueAsNumber, clipDuration=$("clipDuration").valueAsNumber;
  if (clipping && !(clipStart>=0 && clipStart<=3600 && clipDuration>=.5 && clipDuration<=30)) {
    notify("请填写有效的开始秒数和 0.5–30 秒的片段时长。");return;
  }
  const name=$("voiceName").value.trim(), transcript=$("importTranscript").value.trim(), target=replaceTarget;
  const isCurrent=()=>generation===browserGeneration && file===importedFile && expected===state?.library_generation;
  savingVoice=true;
  $("saveVoice").disabled=true; updateButtons();
  try {
    if (!checking && target && !await confirmation("替换参考音？","「"+target.name+"」将使用新的工作室录音副本和本次填写的转写。旧参考和旧转写将移除，已有成品及导入来源文件会保留。","确认替换")) return;
    if (!isCurrent()) return;
    if (checking) setText("referenceCheck","正在检查选中的片段…");
    else {setText("saveVoice","正在保存…");notify("");}
    const endpoint=checking ? "/api/voices/check" :
      target ? "/api/voices/"+encodeURIComponent(target.id)+"/replace" : "/api/voices";
    const payload={name,filename:file.name,transcript,reference_mode:$("referenceMode").value,
      trim_digital_tail:$("trimQuietEdges").checked,reported_interference:$("hasInterference").checked,
      authorization_confirmed:$("importAuthorization").checked,expected_library_generation:expected};
    if (clipping) {
      payload.clip_start_seconds=clipStart;
      payload.clip_duration_seconds=clipDuration;
    }
    payload.audio_base64=await readBase64(file);
    if (!isCurrent()) return;
    const v=await api(endpoint,payload,45000);
    if (!isCurrent()) return;
    if (checking) {
      if (revision===referenceCheckRevision) setText("referenceCheck",describeReferenceCheck(v));
      return;
    }
    writeLocal(VOICE_KEY,v.id);
    const voices=[...(state?.voices || []).filter(voice=>voice.id!==v.id),v];
    if (state) state={...state,voices};
    chosen=v; voiceSignature=null;
    drawVoices(voices);
    prepareSelection(true); sourceTab(false);
    $("voiceSelect").focus();
    refresh().catch(() => {});
    resetImport();
    notify((target ? "已替换参考录音「" : "已保存音色「")+v.name+"」。"+(v.reference_info?.notes || []).join(" "),"ok");
  } catch(e){
    if (isCurrent()) {
      if (checking && revision===referenceCheckRevision) setText("referenceCheck",e.message);
      else if (!checking) notify(e.message);
    }
  } finally{if (generation===browserGeneration) {savingVoice=false;setText("saveVoice",replaceTarget ? "替换并保存" : "保存本地音色");updateButtons();}}
});

function serverBusy(snapshot = state) {
  return !!snapshot?.active_job || snapshot?.reference_busy || snapshot?.engine === "busy" || snapshot?.jobs?.some(job => !terminal.has(job.status));
}
function modelUnloading(snapshot = state) {
  return snapshot?.engine === "loading" && /释放|关闭/.test(snapshot.message || "");
}
function draftText() {
  return $("speechText").value;
}
function inspectText(text) {
  const policy=state?.text_policy;
  if(!policy) return {count:0,error:"正在读取文本输入规则。"};
  const spoken=new RegExp(policy.spoken,"u");
  const chars=Array.from(text);
  const count=chars.filter(c=>spoken.test(c)).length;
  let error="";
  const allowed=policy.punctuation+(policy.line_breaks ?? "\r\n");
  if (chars.length>policy.max_chars) error="这段文字有太多标点或换行。请精简后再试。";
  else if (chars.some(c=>!spoken.test(c) && !allowed.includes(c))) error="请使用汉字、英文字母、数字和常用标点。";
  else if (!count) error="输入要朗读的文字。";
  else if (count>policy.limit) error="每次最多 "+policy.limit+" 个文字、字母或数字，当前 "+count+" 个。";
  return {count,error};
}
function generationBlock(text=draftText(), voice=chosen) {
  if (transcriptEdit || transcriptWorking) return "请先保存或关闭参考转写编辑。";
  if (managingData || savingVoice || deletingVoice) return "正在整理本地资料，请稍候。";
  if (!connected) return "本地服务未连接，连接恢复后即可合成。";
  if (state?.engine==="unconfigured") return "请按 README 准备模型，再打开工作台即可合成。";
  if (engineAction || modelUnloading()) return "请等模型状态切换完成。";
  if (attempt && pendingStages.has(attempt.stage) && !attempt.stopped) {
    return attempt.stage === "waiting" ? "下一条会在后台空闲后提交，可取消等待。" : "当前正在合成，可先停止试听。";
  }
  if (serverBusy() && !flight?.stopped && !attempt?.stopped) return "后台正在处理另一条语音，请等它保存。";
  if (importing) return "先保存参考录音，或返回选择已有音色。";
  if (!voice) return "请选择一个音色。";
  if (voice.sample_only) return "示例仅供试听。请导入有权使用的录音来合成。";
  if (voice.authorized===false && (voice.id!==chosen?.id || !$("authorizeSavedVoice").checked)) {
    return "请确认有权使用这份已保存的录音。";
  }
  return inspectText(text).error;
}
function updateButtons() {
  const e=state?.engine;
  const borrowed = state?.can_unload===false && e==="ready";
  const unloading = modelUnloading();
  const hasJob = !!flight || serverBusy() || attempt?.stage === "waiting";
  $("engineButton").disabled=!connected || !e || e==="unconfigured" || borrowed || engineAction || hasJob || unloading;
  setText("engineButton", e==="unconfigured" ? "模型待安装" : borrowed ? "已有会话托管" : unloading ? "正在卸载…" : e==="loading" ?
    (hasJob ? "正在预热…" : "取消预热") : hasJob ? "合成中" : e==="ready" ? "卸载模型" : "预热模型");
  const reason = generationBlock();
  const retry = attempt?.stage === "error" && attempt.payload.text === draftText() && attempt.payload.voice_id === chosen?.id;
  const waiting = !!flight || serverBusy();
  const activeId=state?.active_job || flight?.id;
  const activeStatus=state?.jobs.find(j=>j.id===activeId)?.status;
  $("deleteVoice").hidden=!chosen || !/^[0-9a-f]{32}$/.test(chosen.id);
  $("voiceActions").hidden=$("deleteVoice").hidden;
  $("editTranscript").hidden=$("deleteVoice").hidden || !!transcriptEdit;
  const transcriptBlocked=deletingVoice || savingVoice || managingData || hasJob || transcriptWorking;
  $("editTranscript").disabled=transcriptBlocked;
  $("transcriptSave").disabled=transcriptBlocked;
  $("transcriptGuess").hidden=!state?.can_preview_transcript || chosen?.authorized!==true;
  $("transcriptGuess").disabled=transcriptBlocked || state?.engine==="unconfigured";
  $("transcriptInput").disabled=transcriptWorking;
  for (const id of ["renameVoice","replaceVoice","deleteVoice","renameSave"]) {
    $(id).disabled=deletingVoice || savingVoice || managingData || hasJob;
  }
  $("clearHistory").disabled=!state?.jobs?.length || hasJob || managingData;
  $("eraseData").disabled=!recentStorage || hasJob || managingData || savingVoice || deletingVoice;
  $("clearCache").disabled=$("eraseData").disabled;
  $("storageRefresh").disabled=managingData;
  $("deleteResult").disabled=managingData || !savedId;
  $("chooseTab").disabled=savingVoice || managingData;
  $("importTab").disabled=savingVoice || managingData;
  $("saveVoice").disabled=savingVoice || managingData;
  $("checkVoice").disabled=savingVoice || managingData || !importedFile;
  $("voiceFile").disabled=savingVoice || managingData;
  $("legacyAuthorization").hidden=importing || chosen?.sample_only || chosen?.authorized!==false;
  $("cancelJob").hidden=!activeId || terminal.has(activeStatus);
  $("cancelJob").disabled=!!cancellingJob || activeStatus==="cancelling";
  setText("cancelJob",$("cancelJob").disabled ? "正在取消…" : "取消合成");
  $("generate").disabled=!!reason;
  const label=retry ? "重试合成" : waiting && !reason ? "合成下一条" : "生成我的声音";
  const labelNode=$("generate").lastChild;
  if (labelNode.nodeValue!==" " + label) labelNode.nodeValue=" " + label;
  setText("generateHint", reason || (waiting ? "当前任务继续保存。下一条会在模型空闲后自动提交。" :
    e === "cold" || e === "error" ? (state?.engine_name==="Windows 原生 GPU"
      ? "直接合成即可。已准备过的声音会复用本机缓存。" : state?.engine_name==="本机 CPU"
      ? "直接合成即可。首次使用新参考音时会先在本机识别录音。" : "合成会先加载模型，首次加载可能需要数分钟。") :
    e === "loading" ? "可以提交文本，模型就绪后开始合成。" : ""));
  updateStop();
}
function engineLabel(text, phase) {
  const label = $("engineState");
  if (label.dataset.state === phase && label.textContent === text) return;
  const indicator = element("i");
  indicator.setAttribute("aria-hidden","true");
  label.replaceChildren(indicator,document.createTextNode(text));
  label.dataset.state=phase;
}
function updateEngine() {
  const packAvailable=typeof state.acoustic_pack_enabled==="boolean";
  $("packOption").hidden=!packAvailable;
  if (!$("acousticPack").disabled) $("acousticPack").checked=state.acoustic_pack_enabled===true;
  $("clearPack").disabled=!state.acoustic_pack_on_disk || managingData || !!state.active_job || state.engine==="loading";
  const packLabel={used:"本次加载已使用声学包。",created:"声学包已生成。",fallback:"本次使用常规模型加载。"};
  const packHint=state.acoustic_pack_on_disk ?
    (state.acoustic_pack_enabled?"下次启动会校验并优先使用。":"现有缓存可单独清理。") :
    (state.acoustic_pack_enabled?"下次启动会创建，约 736 MiB。":"开启后在下次启动时创建，约 736 MiB。");
  setText("packHint",(packLabel[state.acoustic_pack_status] || "")+packHint);
  const unloading = modelUnloading();
  const supportsWarmOnOpen = typeof state.warm_on_open === "boolean";
  $("warmOnOpenOption").hidden = !supportsWarmOnOpen;
  if (!warmPreferencePending) $("warmOnOpen").checked = state.warm_on_open === true;
  $("warmOnOpen").disabled = warmPreferencePending || !supportsWarmOnOpen || unloading;
  const ownsModel = state.can_unload === true && Number.isInteger(state.idle_minutes);
  $("idleOption").hidden = !ownsModel;
  if (ownsModel && !idlePreferencePending) $("idleMinutes").value = String(state.idle_minutes);
  $("idleMinutes").disabled = idlePreferencePending || !ownsModel;
  const cpu=state.engine_name==="本机 CPU";
  setText("idleHint", state.idle_minutes===0 ? (cpu ? "模型会保留在内存。退出启动窗口或手动卸载即可释放。" :
    "关闭所有页面后仍会占用显存。退出启动窗口或手动卸载即可释放。") :
    "所有页面关闭或转入后台后计时。生成和播放期间会保留模型。");
  const nativeGpu=state.engine_name==="Windows 原生 GPU";
  $("checkContentOption").hidden=!nativeGpu;
  const modelName=cpu ? "M5-TTS-50M · CPU" : nativeGpu ? "CosyVoice3 · Windows GPU" : state.engine_name==="本机 GPU" ? "CosyVoice3 · WSL GPU" : "";
  const phaseLabel=unloading ? "正在释放模型" : (engineNames[state.engine] || "状态未知");
  engineLabel([modelName,phaseLabel].filter(Boolean).join(" · "),state.engine);
  const startup = Number.isFinite(state.startup_ms) ? "此次加载 " + seconds(state.startup_ms / 1000) : "";
  const firstRun = state.first_synthesis_done ? "本次会话已完成首次合成" :
    state.engine === "busy" ? "正在进行本次会话的首次合成" : "可开始合成，首条可能较慢";
  setText("engineDetail", cpu || nativeGpu ? [state.message,startup].filter(Boolean).join(" · ") :
    state.engine === "unconfigured" ? state.message : state.engine === "error" ? (state.message || "请重新预热或重试合成") :
    state.engine === "cold" ? "可提前加载，也可以直接合成" :
    state.engine === "loading" ? (state.message || "正在本机加载模型") :
    [firstRun, startup, state.engine==="ready" && state.idle_minutes===0 ? "已选择后台常驻" : ""].filter(Boolean).join(" · "));
  updateButtons();
}
let warmPreferencePending=false;
let idlePreferencePending=false;
$("idleMinutes").addEventListener("change",async()=>{
  if (!state || idlePreferencePending) return;
  idlePreferencePending=true;
  $("idleMinutes").disabled=true;
  try {
    await api("/api/engine/idle-minutes",{minutes:Number($("idleMinutes").value),library_generation:state.library_generation});
  } catch(error) { notify(error.message); }
  finally {
    idlePreferencePending=false;
    try { await refresh(); } catch { $("idleMinutes").disabled=true; }
  }
});
$("warmOnOpen").addEventListener("change",async()=>{
  if (!state || warmPreferencePending) return;
  const enabled=$("warmOnOpen").checked;
  warmPreferencePending=true;
  $("warmOnOpen").disabled=true;
  try {
    await api("/api/engine/warm-on-open",{enabled,library_generation:state.library_generation});
  } catch(error) { notify(error.message); }
  finally {
    warmPreferencePending=false;
    try { await refresh(); } catch { $("warmOnOpen").disabled=true; }
  }
});
$("acousticPack").addEventListener("change",async()=>{
  const control=$("acousticPack");
  control.disabled=true;
  try {await api("/api/engine/acoustic-pack",{enabled:control.checked,library_generation:state.library_generation});}
  catch(error){notify(error.message);}
  finally {control.disabled=false;await refresh().catch(()=>{});}
});
$("engineButton").addEventListener("click",async()=>{
  if (!state || $("engineButton").disabled) return;
  const action=["ready","loading"].includes(state.engine) ? "stop" : "start";
  engineAction=true; updateButtons(); notify("");
  try {
    const request = api("/api/engine/" + action, {}, 30000);
    if (action === "start") prepareAudioOutput();
    await request;
    await refresh();
  } catch(e){notify(e.message);}
  finally{engineAction=false;updateButtons();}
});
const editor=$("speechText");
let composing=false, compositionEndedAt=-Infinity;
editor.value=readLocal(DRAFT_KEY) || "";
function updateEditor() {
  updateTextPreview();
  const limit=state?.text_policy?.limit;
  setText("textCount",limit ? inspectText(draftText()).count+" / "+limit+" 字" : "—");
  setText("exampleText", beforeExample===null ? "填入示例文本" : "恢复原草稿");
  updateButtons();
}
function persistDraft() {
  const persisted=writeLocal(DRAFT_KEY,editor.value);
  setText("draftHint", persisted ? "草稿保存在本机浏览器。" : "浏览器暂不能保存草稿，请在关闭前复制。");
  updateEditor();
}
editor.addEventListener("input",()=>{
  beforeExample=null;
  persistDraft();
});
editor.addEventListener("compositionstart",()=>{composing=true;});
editor.addEventListener("compositionend",()=>{
  composing=false;
  compositionEndedAt=performance.now();
  persistDraft();
});
editor.addEventListener("keydown",event=>{
  if (event.key!=="Enter" || !(event.ctrlKey || event.metaKey) || event.altKey || event.repeat ||
      event.isComposing || composing || event.keyCode===229 || performance.now()-compositionEndedAt<100) return;
  event.preventDefault();
  if (!$("generate").disabled) $("generate").click();
});
$("exampleText").addEventListener("click",()=>{
  if (beforeExample!==null) {
    editor.value=beforeExample;
    beforeExample=null;
  } else {
    if (!state?.default_text || state.default_text===editor.value) return;
    beforeExample=editor.value;
    editor.value=state.default_text;
  }
  persistDraft();
  editor.focus();
});
updateEditor();

function audioPlayer(url,label,preload="none") {
  const a=element("audio"); a.controls=true; a.preload=preload; a.src=sameOrigin(url); a.setAttribute("aria-label",label);bindAudio(a); return a;
}
$("abWait").addEventListener("change", () => {
  const includeWait = $("abWait").checked;
  for (const player of $("examples").querySelectorAll("audio[data-wait-url]")) {
    player.pause();
    player.src = includeWait ? player.dataset.waitUrl : player.dataset.originalUrl;
    player.load();
  }
});

function drawExamples(examples) {
  const sig=JSON.stringify(examples); if(sig===exampleSignature)return;exampleSignature=sig;
  $("listening").hidden = !examples.length;
  const hasWait = examples.some(example => [example.a, example.b].some(track => track?.url && track.wait_url));
  $("abWaitControl").hidden = !hasWait;
  if (!hasWait) $("abWait").checked = false;
  const list=$("examples");
  for (const previous of list.querySelectorAll("audio")) previous.pause();
  list.replaceChildren();
  if(!examples.length){list.append(element("p","本机尚无可用的原速对照样例。","empty")); return;}
  for (const example of examples) {
    const box=element("article");box.append(element("h3",example.title));
    if(example.note)box.append(element("p",example.note,"note"));
    const tracks=element("div",null,"tracks");
    for (const [letter,track] of [["A",example.a],["B",example.b]]) {
      if(!track?.url)continue;
      const row=element("div",null,"track"), title=element("span",letter+" · "+track.label);
      const useWait = $("abWait").checked && track.wait_url;
      const a = audioPlayer(useWait ? track.wait_url : track.url, letter + " " + track.label, "metadata");
      if (track.wait_url) {
        a.dataset.originalUrl = sameOrigin(track.url);
        a.dataset.waitUrl = sameOrigin(track.wait_url);
      }
      title.className="track-label";row.append(title,a);tracks.append(row);
    }
    box.append(tracks);list.append(box);
  }
}
function drawHistory(jobs) {
  const done=jobs.filter(j=>terminal.has(j.status));
  const sig=JSON.stringify(done.map(j=>j.id)); if(sig===jobSignature)return;jobSignature=sig;
  const list=$("jobs"), existing=new Map([...list.querySelectorAll("article")].map(el=>[el.dataset.id,el]));
  if (!done.length) {list.replaceChildren(element("p","生成完成后，你可以在这里回放、定位和保存 WAV。","empty"));return;}
  list.querySelector(".empty")?.remove();
  const ids=new Set(done.map(j=>j.id));
  for(const [id,el] of existing) if(!ids.has(id))el.remove();
  let previous=null;
  for(const j of done) {
    let box=existing.get(j.id);
    if(!box){
      box=element("article");box.dataset.id=j.id;
      const desc=element("div",null,"history-info"), text=String(j.text || "合成录音");desc.append(element("h3",text.length>40?text.slice(0,40)+"…":text));
      const meta=[j.voice_name || "本地音色"];
      if (j.segment_ends?.length) meta.push((j.segment_ends.at(-1)/(2*RATE)).toFixed(1)+" 秒");
      else if (j.duration_ms>0) meta.push((j.duration_ms/1000).toFixed(1)+" 秒");
      if (Number.isInteger(j.reread_segment)) meta.push("重读第 "+j.reread_segment+" 段");
      desc.append(element("span", [...meta,jobNames[j.status]].join(" · "),"meta"));
      if (j.status==="error" && j.error) desc.append(element("p",j.error,"editor-hint"));
      if (j.verify_content && j.status==="done") {
        const checked=(j.text_checks || []).filter(x=>Number.isInteger(x?.chosen_edits));
        const mismatches=checked.filter(x=>x.chosen_edits>0).length;
        desc.append(element("p","已核对 "+checked.length+"/"+j.segments_total+" 段。"+
          (mismatches ? mismatches+" 段转写与原稿有差异，可选段试听。" : checked.length===j.segments_total ? "转写与原稿相符。" : "其余段落请试听。"),"editor-hint"));
      }
      box.append(desc);
      const restore=()=>{
        editor.value=j.text || "";beforeExample=null;
        const v=state.voices.find(x=>x.id===j.voice_id);
        if(v){$("voiceSelect").value=v.id;$("voiceSelect").dispatchEvent(new Event("change"));}
        sourceTab(false);persistDraft();editor.focus({preventScroll:true});
        return v;
      };
      if(j.status==="done" && j.wav_url) {
        const link=element("a","保存 WAV ↓","download");link.href=sameOrigin(j.wav_url);link.download="shengjian-ai-"+j.id+".wav";
        const historyPlayer=audioPlayer(j.wav_url,"回放 "+text);
        box.append(historyPlayer,link);
        if (hasSegments(j)) box.append(segmentReview(j,historyPlayer));
        else if (j.segments_total>1) box.append(element("small","旧记录未保存分段位置，可播放整篇。","editor-hint"));
        if (hasSegments(j)) {
          const select=element("select");
          select.id="segment-"+j.id;
          select.setAttribute("aria-label","选择要重读的段落");
          j.segment_texts.forEach((line,i)=>select.add(new Option((i+1)+" · "+line,String(i+1))));
          const again=element("button","只重读这一段","light");
          again.type="button";again.id="reread-"+j.id;
          again.title="另存一份成品，其余段落沿用原录音";
          again.onclick=()=>rereadFromResult(j,Number(select.value));
          const byNumber=element("details",null,"segment-details");
          byNumber.append(element("summary","按段号重读"),select,again);
          box.append(byNumber);
        }
      } else {
        const recover=element("button","恢复原稿","light");
        recover.onclick=()=>notify(restore() ? "已恢复文本和音色。可以重新合成。" :
          "已恢复文本。请确认参考音色后重新合成。","ok");
        box.append(recover);
        if (j.paragraph_identity) {
          const label=j.segments_done>0 ? "继续合成 · 已保存 "+j.segments_done+" 段" : "重试失败的首段";
          const resume=element("button",label,"light");
          resume.onclick=()=>{
            const voice=state.voices.find(v=>v.id===j.voice_id);
            if (!voice) {notify("原参考录音已移除。请选择音色重新合成。");return;}
            if (voice.authorized!==true) {notify("请先恢复原稿，再确认有权使用参考录音。");return;}
            const blocked=generationBlock(j.text,voice);
            if (blocked) {notify(blocked);return;}
            restore();
            generate(j.id);
          };
          box.append(resume);
        }
      }
      const remove=element("button","删除","link danger-link");
      remove.type="button"; remove.dataset.action="delete-job";
      remove.setAttribute("aria-label","删除这条记录："+text);
      remove.addEventListener("click",()=>deleteResults(j));
      box.append(remove);
    }
    if(box.previousElementSibling!==previous || box.parentElement!==list) list.insertBefore(box,previous?previous.nextElementSibling:list.firstElementChild);
    previous=box;
  }
}
function forgetResult() {
  stopSegment();
  $("resultSegments").replaceChildren();
  const audio=$("resultAudio");
  audio.pause(); audio.removeAttribute("src"); audio.load();
  $("download").removeAttribute("href"); $("download").removeAttribute("download");
  savedId=null; $("finished").hidden=true;
}
function dropHistoryFromScreen(ids=null) {
  const affected=id => !ids || ids.has(id);
  if (savedId && affected(savedId)) forgetResult();
  if (attempt && !pendingStages.has(attempt.stage) && affected(attempt.id)) {
    clearSpeaker(); speaker=null; attempt=null;
    $("resultError").hidden=true; setText("resultError","");
    $("jobProgress").hidden=true; setJobStatus("等待生成");
    setText("playStatus","开始生成后将以 1× 播放");
    outPeaks=[]; repaint();
  }
  if (state) {
    state={...state,jobs:(state.jobs || []).filter(j=>!affected(j.id))};
    drawHistory(state.jobs);
  }
}
async function deleteResults(job=null) {
  if (managingData) return;
  const summary=job ? "将删除这条记录的目标文本和工作室保存的 WAV。参考声音和已经另存的文件会保留。" :
    "将删除工作室的全部生成记录、记录里的目标文本和对应 WAV，包括失败与取消记录。参考声音、浏览器草稿和另存的 WAV 会保留。";
  if (!await confirmation(job ? "删除这条生成记录？" : "清空全部生成记录？",summary,job ? "确认删除" : "确认清空")) return;
  managingData=true; updateButtons();
  try {
    if (job) await api("/api/jobs/"+encodeURIComponent(job.id),undefined,35000,"DELETE");
    else await api("/api/jobs/clear",{confirmed:true},60000);
    dropHistoryFromScreen(job ? new Set([job.id]) : null);
    await refresh();
    notify(job ? "已删除这条记录及其在工作室的 WAV。" : "已清空生成记录和工作室保存的成品。","ok");
    if ($("localData").open) await readStorage();
  } catch(error) {notify(error.message);}
  finally {managingData=false;updateButtons();}
}
$("clearHistory").addEventListener("click",()=>deleteResults());
$("deleteResult").addEventListener("click",()=>{if(savedId) deleteResults({id:savedId});});
function formatSpace(bytes) {
  if (!Number.isFinite(bytes)) return "未统计";
  if (bytes < 1024) return bytes+" B";
  if (bytes < 1048576) return (bytes/1024).toFixed(1)+" KiB";
  return (bytes/1048576).toFixed(1)+" MiB";
}
function displayStorage(storage) {
  recentStorage=storage;
  const usage=$("diskUsage");
  usage.replaceChildren();
  for (const [label,amount] of [["参考声音",storage.voices],["生成记录",storage.jobs],["可再生缓存",storage.cache]]) {
    const group=element("div");
    group.append(element("span",label),element("strong",formatSpace(amount?.bytes)));
    if (amount && Number.isInteger(amount.count)) group.append(element("small",amount.count+" 项"));
    usage.append(group);
  }
  const places=$("storageLocations");
  places.replaceChildren();
  for (const item of storage.locations || []) {
    const row=element("div"),detail=element("dd");
    if (item.path) detail.append(element("code",item.path));
    if (item.detail) detail.append(element("span",item.detail));
    row.append(element("dt",item.label),detail); places.append(row);
  }
  if (storage.attention?.length) {
    const row=element("div"),detail=element("dd");
    for (const path of storage.attention) detail.append(element("code",path));
    row.append(element("dt","保留供你查看"),detail); places.append(row);
  }
  updateButtons();
}
async function readStorage() {
  const seq=++storageReadSerial;
  try {
    const storage=await api("/api/storage",undefined,15000);
    if (seq!==storageReadSerial) return;
    displayStorage(storage);
    setText("storageStatus","已统计的工作室文件共 "+formatSpace(storage.total_bytes)+"。"+(storage.unmanaged_count ? "另有 "+storage.unmanaged_count+" 项未归入托管资料。" : ""));
  } catch(error) {
    if (seq!==storageReadSerial) return;
    recentStorage=null; updateButtons();
    setText("storageStatus","暂时无法读取占用。"+error.message+" 请点击刷新占用。");
  }
}
$("localData").addEventListener("toggle",()=>{if ($("localData").open && !managingData) readStorage();});
$("dataLink").addEventListener("click",()=>{$("localData").open=true;});
$("storageRefresh").addEventListener("click",readStorage);
const eraseChannel = typeof BroadcastChannel==="function" ? new BroadcastChannel("shengjian-workspace-erase") : null;
function clearBrowserData(serverGeneration) {
  motion?.reset();
  ++browserGeneration;
  lastErasedGeneration=serverGeneration;
  if (fileReader?.readyState===FileReader.LOADING) fileReader.abort();
  fileReader=null;
  if ($("confirmDialog").open) $("confirmDialog").close("cancel");
  savingVoice=false; deletingVoice=false;
  let cleared=window.StudioAppearance.reset();
  try {
    localStorage.removeItem(DRAFT_KEY); localStorage.removeItem(VOICE_KEY);
    cleared=cleared && localStorage.getItem(DRAFT_KEY)===null && localStorage.getItem(VOICE_KEY)===null;
  } catch {cleared=false;}
  ++stateSerial;
  preparationPaused=true; preparedSignal=null; beforeExample=null;
  editor.value=""; $("authorizeSavedVoice").checked=false;
  setText("draftHint",cleared ? "草稿保存在本机浏览器。" : "请在浏览器的站点设置中清除本工作室数据。");
  silence(); speaker=null;
  attempt=null; flight=null; observedJob=null;
  sourceTab(false); resetImport(); closeRename();
  chosen=null; voiceSignature=null; jobSignature=null;
  if (state) state={...state,library_generation:serverGeneration,voices:[],jobs:[]};
  showReference().catch(()=>{});
  drawVoices([]); drawHistory([]);
  forgetResult(); outPeaks=[]; repaint();
  $("resultError").hidden=true; setText("resultError","");
  $("jobProgress").hidden=true;
  setJobStatus("等待生成");
  setText("playStatus","开始生成后将以 1× 播放");
  setText("audibleTiming","");delete $("audibleTiming").dataset.ms;
  for (const id of ["mFirst","mOnset","mBrowser","mEof"]) setText(id,"—");
  setText("resultCaption","已保存成品");
  updateEditor();
  return cleared;
}
if (eraseChannel) eraseChannel.onmessage=event=>{
  if (event.data==="pause-preparation") {
    preparationPaused=true;
    return;
  }
  if (event.data?.action!=="erase" || !Number.isSafeInteger(event.data.generation) ||
      event.data.generation===lastErasedGeneration) return;
  const cleared=clearBrowserData(event.data.generation); refresh().catch(()=>{});
  if ($("localData").open) readStorage();
  notify(cleared ? "工作室数据已在另一个标签页清理，本页草稿和播放器已清空。" : "请检查浏览器设置，确认草稿已清理。",cleared ? "ok" : "error");
};
async function manageStorage(action) {
  if (managingData) return;
  ++storageReadSerial;
  managingData=true; updateButtons();
  let confirmed=false;
  try {
    const preview=await api("/api/storage/preview",{action},20000);
    const erase=action==="erase";
    const summary=preview.summary+(erase ? "\n\n其他浏览器或地址的草稿，以及系统备份，需分别清理。" : "");
    if (!await confirmation(erase ? "删除全部个人数据？" : action==="pack" ? "清理声学启动包？" : "清理可再生缓存？",summary,erase ? "确认删除全部" : "确认清理")) return;
    confirmed=true;
    if (action!=="pack") {
      preparationPaused=true;
      eraseChannel?.postMessage("pause-preparation");
    }
    setText("storageStatus","正在处理，完成后会核对结果…");
    const result=await api("/api/storage/confirm",{action,token:preview.token},150000);
    if (result.verified!==true) throw Error("工作室尚未确认清理结果。");
    let browserCleared=true;
    if (erase) {
      browserCleared=clearBrowserData(result.library_generation);
      eraseChannel?.postMessage({action:"erase",generation:result.library_generation});
    }
    if (result.storage) displayStorage(result.storage);
    const message=result.message+(browserCleared ? "" : " 请另在浏览器站点设置中清除草稿。");
    setText("storageStatus",message);
    notify(message,browserCleared ? "ok" : "error");
    await refresh();
  } catch (error) {
    const retry=confirmed && !error.status ? " 未能确认处理结果，请先刷新占用再重试。" : " 请刷新占用后重新查看影响范围。";
    setText("storageStatus",error.message+retry);
    notify(error.message+retry);
    try {displayStorage(await api("/api/storage",undefined,15000));} catch {recentStorage=null;}
    refresh().catch(()=>{});
  } finally {managingData=false;updateButtons();}
}
$("clearCache").addEventListener("click",()=>manageStorage("cache"));
$("clearPack").addEventListener("click",()=>manageStorage("pack"));
$("eraseData").addEventListener("click",()=>manageStorage("erase"));
let stateSerial=0;
let audioFormatSignature="";
function updateMediaOptions() {
  const formats=audioFormats(), signature=JSON.stringify(formats);
  if (signature===audioFormatSignature) return;
  audioFormatSignature=signature;
  $("voiceFile").accept=formats.imports.map(ext=>"."+ext).join(",");
  const names={wav:"WAV",mp3:"MP3",flac:"FLAC",m4a:"M4A",aac:"AAC",ogg:"OGG",opus:"Opus",aiff:"AIFF",wma:"WMA"};
  setText("audioFormatsHint",formats.imports.filter(ext=>names[ext]).map(ext=>names[ext]).join("、")+" · 最大 20 MiB");
  $("clipReferenceOption").hidden=!formats.clip && formats.imports.length<2;
  const menu=$("exportFormat"), previous=menu.value;
  menu.replaceChildren(...formats.exports.map(opt=>{
    const option=new Option(opt.label,opt.id);return option;
  }));
  if (formats.exports.some(opt=>opt.id===previous)) menu.value=previous;
  menu.disabled=formats.exports.length<2;
  updateExportLink();
}
async function refresh() {
  const seq=++stateSerial;
  let next;
  try {
    next=await api("/api/state");
  } catch (error) {
    if (seq!==stateSerial) return null;
    connected=false;
    engineLabel("服务未连接","offline");
    setText("engineDetail","正在尝试连接本地服务。");
    updateButtons();
    throw error;
  }
  if (seq!==stateSerial) return null;
  const initial=state===null;
  if (!connected || (next.engine==="cold" && state?.engine!=="cold") ||
      (!next.reference_preparation && next.engine==="ready" && state?.engine!=="ready")) {
    preparedSignal=null;
  }
  state=next;connected=true;
  updateMediaOptions();
  if(initial) updateEditor();
  if (savedId && !(next.jobs || []).some(j=>j.id===savedId)) {
    dropHistoryFromScreen(new Set([savedId]));
  }
  drawVoices(next.voices || []);
  prepareSelection();
  drawExamples(next.examples || []);
  drawHistory(next.jobs || []);
  if (!flight && !attempt && next.active_job) observedJob=next.active_job;
  if (!attempt && observedJob) {
    const job=(next.jobs || []).find(j=>j.id===observedJob);
    if (job) {
      updateJob(null,job);
      setText("playStatus", job.status==="done" ? "成品已保存，可以从头播放。" :
        terminal.has(job.status) ? "可在生成记录里恢复原稿。" : "这条任务正在后台进行。完成后可回放，也可以取消。");
      if (job.status==="error") {setText("resultError",job.error || "生成失败，请恢复原稿后重试。");$("resultError").hidden=false;}
    }
    if (!job || terminal.has(job.status)) observedJob=null;
  }
  updateEngine();
  return next;
}
async function loopState() {
  try { await refresh(); } catch {}
  setTimeout(loopState,flight || state?.engine==="loading" ? 1200 : 3500);
}
document.addEventListener("visibilitychange",()=>{if (!document.hidden) refresh().catch(()=>{});});

function setJobStatus(text, style="") {
  const label=$("jobStatus"), className="monitor-state"+(style ? " "+style : "");
  if (label.textContent===text && label.className===className) return;
  const indicator=element("i");
  indicator.setAttribute("aria-hidden","true");
  label.replaceChildren(indicator,document.createTextNode(text));
  label.className=className;
}
function updateExportLink() {
  if (!savedId) return;
  const ext=$("exportFormat").value || "wav";
  const label=audioFormats().exports.find(opt=>opt.id===ext)?.label || "WAV";
  const path="/api/jobs/"+encodeURIComponent(savedId)+(ext==="wav"?"/wav":"/export/"+encodeURIComponent(ext));
  $("download").href=sameOrigin(path);
  $("download").download="shengjian-ai-"+savedId+"."+ext;
  setText("download","保存 "+label+" ↓");
}
$("exportFormat").addEventListener("change",updateExportLink);
function updateJob(run,j) {
  if (attempt!==run) return;
  const step=j.status==="done" ? 2 : j.stage==="waiting_pcm" || j.stage==="streaming" ? 1 : 0;
  $("jobProgress").hidden=terminal.has(j.status) && j.status!=="done";
  Array.from($("jobProgress").children).forEach((item,i)=>{
    item.dataset.reached=String(i<=step);
    if (i===step) item.setAttribute("aria-current","step"); else item.removeAttribute("aria-current");
  });
  const label=stageNames[j.stage] || jobNames[j.status] || "状态未知";
  const detail=j.status==="running" && j.segments_total>1
    ? " · "+j.segments_done+" / "+j.segments_total+" 段完成" : "";
  setJobStatus(label+detail,
               j.status==="done" ? "done" : j.status==="running" ? "active" : "");
  setText("mFirst",ms(j.first_pcm_ms));
  setText("mOnset",ms(j.onset_ms));
  setText("mEof",ms(j.eof_ms));
  if (j.status==="done" && j.wav_url) {
    const url=sameOrigin(j.wav_url), audio=$("resultAudio");
    if (audio.src!==url) audio.src=url;
    if (savedId!==j.id) {
      $("resultSegments").replaceChildren(...(hasSegments(j)?[segmentReview(j,audio)]:[]));
    }
    savedId=j.id;
    updateExportLink();
    setText("resultCaption","本次成品 · 1×");
    $("finished").hidden=false;
    $("deleteResult").disabled=managingData;
  }
}

function prepareAudioOutput() {
  try {
    const AudioAPI = window.AudioContext || window.webkitAudioContext;
    if (!context || context.state === "closed") context = new AudioAPI();
    if (context.state === "running") return Promise.resolve(true);
    // Called synchronously by a trusted click so browsers can unlock the device.
    const output = context;
    let timer;
    const timeout = new Promise(resolve => { timer = setTimeout(() => resolve(false), 1200); });
    return Promise.race([output.resume().then(() => output.state === "running"), timeout])
      .catch(() => false)
      .finally(() => clearTimeout(timer));
  } catch {
    return Promise.resolve(false);
  }
}

function ownsPlayer(player) {
  return speaker===player && attempt===player.run && !player.controller.signal.aborted;
}
function quietLeadFrames(samples, rate, capMs=48) {
  const keep = Math.ceil(rate * 120 / 1000);
  const cap = Math.max(0, Math.min(Math.floor(rate * capMs / 1000), samples.length - keep));
  let quiet = 0;
  while (quiet < cap && Math.abs(samples[quiet]) <= 32 / 32768) quiet++;
  // Leave a guard before the first sample that exceeds the peak threshold.
  return Math.max(0, quiet - Math.ceil(rate * 12 / 1000));
}
function newSpeaker(run) {
  silence();
  const player = {
    run, enabled:true, ended:false, scheduled:false, nodes:new Set(), next:0,
    controller:new AbortController(),
    quickStart:new URLSearchParams(location.search).get("quick-start")==="1",
  };
  const stopped=new Promise(resolve => { player.cancelWait=resolve; });
  speaker=player;
  player.ready=Promise.race([prepareAudioOutput(),stopped]).then(ready => {
    if (ready || !ownsPlayer(player)) return;
    player.enabled=false;
    if (run.stage!=="waiting") setText("playStatus","浏览器音频未就绪，成品保存后可手动回放。");
    updateStop();
  });
  return player;
}
function schedule(player,samples) {
  if (!ownsPlayer(player) || !player.enabled || context?.state!=="running") return;
  const buffer=context.createBuffer(1,samples.length,RATE);
  buffer.copyToChannel(samples,0);
  const source=context.createBufferSource();
  source.buffer=buffer;
  source.connect(context.destination);
  const start=Math.max(player.next,context.currentTime+.012);
  if (!player.scheduled) player.firstStart=start;
  audioStarts.set(source,start);
  player.next=start+samples.length/RATE;
  player.nodes.add(source);
  source.onended=() => {
    source.disconnect();
    player.nodes.delete(source);
    if (!ownsPlayer(player) || !player.ended || player.nodes.size) return;
    if (player.enabled) setText("playStatus","播放完毕 · 1×");
    updateStop();
  };
  source.start(start);
  observePlaybackOnset(player,samples,start);
  motion?.wake();
  if (!player.scheduled) {
    player.scheduled=true;
    setText("playStatus","正在原速试听 · 可随时停止");
  }
}
function observePlaybackOnset(player,samples,start) {
  if (player.onsetFound) return;
  // Carry a 10 ms RMS window across network packets; a playback gap breaks the run.
  let w=player.onsetWindow;
  if (!w || start-w.end>.002) w=player.onsetWindow={sum:0,count:0,voiced:0};
  w.end=start+samples.length/RATE;
  const width=Math.round(RATE*.010);
  for (let i=0;i<samples.length;i++) {
    if (!w.count) w.windowStart=start+i/RATE;
    w.sum+=samples[i]*samples[i];
    if (++w.count<width) continue;
    const voiced=w.sum/width>=.0001; // -40 dBFS
    if (voiced && !w.voiced) w.first=w.windowStart;
    w.voiced=voiced?w.voiced+1:0;
    w.count=0;w.sum=0;
    if (w.voiced<4) continue;
    const stamp=context.getOutputTimestamp?.();
    const at=stamp?.performanceTime>0
      ? stamp.performanceTime+1000*(w.first-stamp.contextTime)
      : performance.now()+1000*(w.first-context.currentTime);
    const elapsed=Math.max(0,at-player.run.started);
    player.onsetFound=true;
    $("audibleTiming").dataset.ms=String(Math.round(elapsed));
    setText("audibleTiming","点击到开口约 "+(elapsed/1000).toFixed(2)+" 秒");
    return;
  }
}
async function readPcm(id,player,clickTime) {
  const res=await fetch("/api/jobs/"+encodeURIComponent(id)+"/pcm",{
    cache:"no-store", signal:player.controller.signal,
  });
  if (!ownsPlayer(player)) return;
  if (!res.ok || !res.body) throw Error("流式试听不可用，成品保存后可回放。");
  for (const [header,expected] of [["X-Sample-Rate",RATE],["X-Channels",1],["X-Bit-Depth",16]]) {
    const value=res.headers.get(header);
    if (value!==null && Number(value)!==expected) throw Error("试听音频格式有误，请回放保存的 WAV。");
  }
  const reader=res.body.getReader();
  let odd=null, received=false, winCount=0, peak=0;
  try {
    while (ownsPlayer(player)) {
      const {value,done}=await reader.read();
      if (!ownsPlayer(player)) return;
      if (done) break;
      if (!value?.length) continue;
      let bytes=value;
      if (odd!==null) {
        bytes=new Uint8Array(value.length+1);
        bytes[0]=odd;bytes.set(value,1);odd=null;
      }
      const count=Math.floor(bytes.length/2);
      if (bytes.length%2) odd=bytes[bytes.length-1];
      if (!count) continue;
      const first = !received;
      if (first) {
        received=true;
        setText("mBrowser",ms(performance.now()-clickTime));
        if (player.enabled) await player.ready;
        if (!ownsPlayer(player)) return;
      }
      const view=new DataView(bytes.buffer,bytes.byteOffset,2*count), samples=new Float32Array(count);
      for (let i=0;i<count;i++) {
        const s=view.getInt16(2*i,true)/32768;samples[i]=s;peak=Math.max(peak,Math.abs(s));
        if (++winCount===240) {outPeaks.push(peak);peak=0;winCount=0;}
      }
      const start = first && player.quickStart ? quietLeadFrames(samples,RATE) : 0;
      schedule(player,samples.subarray(start));
      repaint();
    }
    if (odd!==null) throw Error("试听收到了不完整的 PCM 采样，请回放保存的 WAV。");
    if (!received) throw Error("本次未收到试听音频，成品保存后可回放。");
    if (winCount) outPeaks.push(peak);
    player.envelopeComplete = true;
  } finally {
    reader.releaseLock();
    player.ended=true;
    if (ownsPlayer(player)) {
      if (player.scheduled && !player.nodes.size) setText("playStatus","播放完毕 · 1×");
      updateStop();
      repaint();
    }
  }
}
async function followJob(run,id) {
  let errors=0;
  while (run.generation===browserGeneration) {
    try {
      const job=await api("/api/jobs/"+encodeURIComponent(id));
      if (run.generation!==browserGeneration) return null;
      if (job.id!==id || !Object.hasOwn(jobNames,job.status)) throw Error("工作台返回了不匹配的任务状态。");
      updateJob(run,job);
      errors=0;
      if (terminal.has(job.status)) return job;
    } catch (error) {
      if (++errors>=4) throw error;
    }
    await wait(550);
  }
  return null;
}
async function waitForSlot(run) {
  let errors=0;
  while (attempt===run && run.generation===browserGeneration && run.stage==="waiting") {
    if (!flight) {
      try {
        const latest=await refresh();
        if (attempt!==run || run.generation!==browserGeneration) return false;
        if (latest && !serverBusy(latest) && !modelUnloading(latest)) return true;
        errors=0;
      } catch {
        if (++errors>=4) throw Error("无法确认后台状态。这条合成尚未提交，请在连接恢复后重试。");
      }
    }
    await wait(450);
  }
  return false;
}
function submit(run) {
  run.stage="submitting";
  flight=run;
  return api("/api/jobs",run.payload,12000);
}
async function generate(resumeId=null,reread=null) {
  if (generationBlock()) return;
  const queued=!!flight || serverBusy();
  const run={stage:queued ? "waiting" : "submitting", stopped:false, started:performance.now(), generation:browserGeneration,
             payload:{voice_id:chosen.id,text:draftText(),authorization_confirmed:$("authorizeSavedVoice").checked}};
  if (resumeId) run.payload.resume_id=resumeId;
  if (state?.engine_name==="Windows 原生 GPU" && $("checkContent").checked) run.payload.verify_content=true;
  if (reread) Object.assign(run.payload,reread);
  attempt=run; observedJob=null;
  setText("audibleTiming","");
  delete $("audibleTiming").dataset.ms;
  // Dispatch first when the server is idle, so opening the audio device cannot delay a request.
  let submission=queued ? null : submit(run);
  const player=newSpeaker(run);
  notify("");
  if (savedId) setText("resultCaption","上一条成品 · 1×");
  $("resultError").hidden=true;
  $("jobProgress").hidden=true;
  setText("resultError","");
  setJobStatus(queued ? "等上一条完成" : "正在提交", "active");
  setText("playStatus",queued ? "上一条仍在保存。后台空闲后会提交本条。" : "已提交合成，等待音频数据。");
  for (const id of ["mFirst","mOnset","mBrowser","mEof"]) setText(id,"—");
  outPeaks=[];
  repaint();
  updateButtons();
  try {
    if (queued) {
      if (!await waitForSlot(run) || attempt!==run || run.generation!==browserGeneration || run.stage!=="waiting") return;
      submission=submit(run);
      setJobStatus("正在提交","active");
      setText("playStatus","已提交合成，等待音频数据。");
      updateButtons();
    }
    const job=await submission;
    if (run.generation!==browserGeneration) return;
    if (typeof job.id!=="string" || !job.id) throw Error("服务未确认合成编号。");
    run.id=job.id;updateButtons();
    run.stage="submitted";
    updateJob(run,job);
    if (ownsPlayer(player)) {
      readPcm(job.id,player,run.started).catch(error=>{
        if (!ownsPlayer(player)) return;
        clearSpeaker(player);
        player.error=error.message || "流式试听未完成，成品可从头播放。";
        setText("playStatus",player.error);
        updateStop();
      });
    }
    const result=await followJob(run,job.id);
    if (!result || run.generation!==browserGeneration) return;
    if(result.status==="cancelled" || result.status==="interrupted") {
      run.stage=result.status;
      clearSpeaker(player);
      if(attempt===run) setText("playStatus","本次未保存成品。可从合成记录恢复原稿。");
      return;
    }
    if (result.status==="error") throw Error(result.error || "合成失败，请重试。");
    run.stage="done";
    if (attempt===run && (run.stopped || !player.enabled || (!player.scheduled && player.ended))) {
      setText("playStatus",run.stopped ? "试听已停止。成品已保存，可以从头播放。" :
        player.error || "成品已保存，可以从头播放。");
    }
  } catch (error) {
    const submitted=run.stage==="submitted";
    const uncertain=run.stage==="submitting" && !error.status;
    run.stage="error";
    clearSpeaker(player);
    if (attempt===run) {
      setJobStatus(uncertain ? "提交未确认" : "合成未完成");
      $("jobProgress").hidden=true;
      setText("resultError",uncertain ? "未能确认提交结果。请先查看成品记录，避免重复生成。" :
        (error.message || "本次合成未完成。"));
      $("resultError").hidden=false;
      setText("playStatus",submitted ? "试听已停止，可在服务就绪后重试。" : "草稿已保留，可检查状态后重试。");
    }
  } finally {
    if (flight===run) flight=null;
    if (attempt===run) {
      updateButtons();
      refresh().catch(() => {});
    }
  }
}
$("generate").addEventListener("click",()=>generate());
$("cancelJob").addEventListener("click",async()=>{
  const id=state?.active_job || flight?.id;
  if(!id || cancellingJob) return;
  cancellingJob=id;updateButtons();
  try {
    const job=await api("/api/jobs/"+encodeURIComponent(id)+"/cancel",{});
    if(flight?.id===id && job.status!=="done") silence();
    if(attempt?.id===id) updateJob(attempt,job);
    await refresh();
  } catch(e) {notify(e.message);}
  finally {cancellingJob=null;updateButtons();}
});

loopState();repaint();
