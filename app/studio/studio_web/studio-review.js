"use strict";

let previewTimer, previewRevision=0, segmentPlayback=null;

function updateTextPreview() {
  const revision=++previewRevision, text=editor.value;
  clearTimeout(previewTimer);
  $("textPreviewList").replaceChildren();
  $("textPreview").hidden=true;
  setText("textPreviewStatus","");
  if (composing || !text.trim() || !connected) return;
  previewTimer=setTimeout(async()=>{
    try {
      const {segments}=await api("/api/text/preview",{text});
      if(revision!==previewRevision) return;
      setText("textPreviewStatus","将分 "+segments.length+" 段朗读。");
      $("textPreviewStatus").dataset.level="";
      for(const segment of segments) {
        const row=element("li",segment.text);
        if(segment.reading!==segment.text) row.append(element("small","读作「"+segment.reading+"」"));
        $("textPreviewList").append(row);
      }
      $("textPreview").hidden=false;
    } catch(error) {
      if(revision!==previewRevision) return;
      $("textPreviewStatus").dataset.level="error";
      setText("textPreviewStatus",error.message);
    }
  },250);
}

function hasSegments(job) {
  return job.segments_total>1 && job.segment_texts?.length===job.segments_total &&
    job.segment_ends?.length===job.segments_total && job.segment_ends.every((end,i,all)=>
      Number.isSafeInteger(end) && end%2===0 && end>(all[i-1] || 0));
}

function stopSegment() {
  if (!segmentPlayback) return;
  const {audio,timer,events}=segmentPlayback;
  segmentPlayback=null;
  clearTimeout(timer);
  events.abort();
  audio.pause();
}

function playSegment(audio,start,end) {
  stopSegment();
  silence();
  const range={audio,timer:0,events:new AbortController()};
  segmentPlayback=range;
  const opts={signal:range.events.signal};
  function check() {
    if(segmentPlayback!==range) return;
    clearTimeout(range.timer);
    if(audio.currentTime>=end || audio.ended) {
      stopSegment();
      audio.currentTime=end;
    } else if (!audio.paused) {
      range.timer=setTimeout(check,Math.min(150,Math.max(8,(end-audio.currentTime)*1000)));
    }
  }
  function begin() {
    if(segmentPlayback!==range) return;
    audio.currentTime=start;
    audio.play().then(check).catch(error=>{
      if(segmentPlayback!==range) return;
      stopSegment();notify("未能播放本段。"+error.message);
    });
  }
  audio.addEventListener("timeupdate",check,opts);
  audio.addEventListener("ended",check,opts);
  audio.addEventListener("pause",()=>{if(segmentPlayback===range && audio.paused) stopSegment();},opts);
  audio.addEventListener("error",()=>{stopSegment();notify("未能读取这一段录音。");},opts);
  if(audio.readyState>=1) begin();
  else {
    audio.addEventListener("loadedmetadata",begin,{once:true,...opts});
    audio.load();
  }
}

function rereadFromResult(job,number) {
  const voice=state?.voices.find(v=>v.id===job.voice_id);
  if(!voice?.authorized) {notify("请先确认原参考声音仍在声音库中，并已授权使用。");return;}
  const blocked=generationBlock(job.text,voice);
  if(blocked) {notify(blocked);return;}
  editor.value=job.text;
  beforeExample=null;
  $("voiceSelect").value=voice.id;
  $("voiceSelect").dispatchEvent(new Event("change"));
  sourceTab(false);persistDraft();
  generate(null,{reread_id:job.id,reread_segment:number});
}

function segmentReview(job,audio) {
  const details=element("details",null,"segment-details"), list=element("ol");
  details.append(element("summary","逐段试听与重读 · "+job.segments_total+" 段"),list);
  job.segment_texts.forEach((reading,i)=>{
    const start=(job.segment_ends[i-1] || 0)/(2*RATE), end=job.segment_ends[i]/(2*RATE);
    const row=element("li"), check=job.text_checks?.[i];
    row.append(element("small","第 "+(i+1)+" 段 · "+start.toFixed(1)+"–"+end.toFixed(1)+" 秒"+(job.segment_sources?"":" · 合成文本")),
               element("p",job.segment_sources?.[i] ?? reading));
    if(Number.isInteger(check?.chosen_edits)) {
      const label=element("small",check.chosen_edits ?
        "机器核对差异 "+check.chosen_edits+" 字"+(typeof check.heard==="string"?" · 识别为「"+check.heard+"」":" · 旧记录未保存转写") : "机器核对相符");
      label.dataset.level=check.chosen_edits?"difference":"match";
      row.append(label);
    } else row.append(element("small",job.verify_content?"这段未取得核对结果":"未经机器核对"));
    const actions=element("div",null,"segment-actions");
    const play=element("button","试听本段","link"), again=element("button","重读本段","link");
    play.type=again.type="button";play.onclick=()=>playSegment(audio,start,end);
    again.title="另存一份成品，保留其余段落的原录音";
    again.onclick=()=>rereadFromResult(job,i+1);
    actions.append(play,again);row.append(actions);list.append(row);
  });
  return details;
}
