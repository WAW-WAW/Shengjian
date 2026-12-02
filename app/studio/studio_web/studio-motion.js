"use strict";

// Read playback clocks and PCM envelopes without inserting anything into the audio graph.
function createStudioMotion(canvas, playback) {
  if (typeof ResizeObserver!=="function" || typeof IntersectionObserver!=="function") return null;
  const g = canvas?.getContext("2d");
  if (!g) return null;
  const quiet = matchMedia("(prefers-reduced-motion: reduce)");
  const root = document.documentElement;
  const reduced = () => quiet.matches || root.dataset.motion === "off";
  let inkColor, highlight;
  function readPalette() {
    const palette = getComputedStyle(root);
    inkColor = palette.getPropertyValue("--resonance-ink").trim() || "#9bc8fc";
    highlight = palette.getPropertyValue("--resonance-hi").trim() || "#fffaf2";
  }
  readPalette();
  const entered = performance.now();
  const indicators = [...document.querySelectorAll(".brandmark, .scope")];
  const visible = new Set([canvas]);
  let frame = 0, lastDraw = -Infinity, lastEnergy = -1;
  let media = null, sourceUrl = "", envelope = null, reading = null, readTried = false;
  let width = 0, height = 0;

  function forgetAudio() {
    reading?.abort();
    reading = null;
    sourceUrl = "";
    envelope = null;
    readTried = false;
    media = null;
  }

  function indicate(current) {
    const energy = current ? Math.min(1,Math.sqrt(current.level)*1.4) : 0;
    const step = Math.round(energy*40);
    if (step === lastEnergy) return;
    lastEnergy = step;
    for (const indicator of indicators) indicator.style.setProperty("--voice-energy",String(step/40));
  }

  // Saved takes that were not streamed in this page have no resident envelope.
  // At most one bounded local WAV is sampled, and only for the current playing element.
  async function loadEnvelope(url) {
    readTried = true;
    const controller = new AbortController();
    reading = controller;
    try {
      const local = new URL(url);
      if (local.origin !== location.origin) return;
      const response = await fetch(local, {cache:"no-store",signal:controller.signal});
      const length = Number(response.headers.get("Content-Length"));
      if (!response.ok || !(length > 0 && length <= 4 * 1024 * 1024)) {
        await response.body?.cancel();
        return;
      }
      const bytes = await response.arrayBuffer();
      if (reading === controller && sourceUrl === url && bytes.byteLength === length) {
        envelope = playback.readEnvelope(bytes);
        wake();
      }
    } catch { /* Playback remains native when its waveform is unavailable. */ }
    finally { if (reading === controller) reading = null; }
  }

  function signal() {
    if (media && (!media.isConnected || media.currentSrc !== sourceUrl)) forgetAudio();
    if (media && !media.paused && !media.ended && !media.seeking &&
        media.readyState >= 3 && !media.muted && media.volume > 0) {
      const peaks = playback.envelopeFor(media) || envelope;
      if (!peaks && !readTried) loadEnvelope(sourceUrl);
      if (peaks?.length && Number.isFinite(media.duration) && media.duration > 0) {
        const i = Math.min(peaks.length - 1, Math.floor(media.currentTime / media.duration * peaks.length));
        return {time:media.currentTime,level:peaks[i] * media.volume};
      }
    }
    return playback.streamSignal();
  }

  function sparkle(x, y, size) {
    const halo = g.createRadialGradient(x,y,0,x,y,size*2.1);
    halo.addColorStop(0,"rgba(244,238,255,.60)");
    halo.addColorStop(.27,"rgba(207,202,255,.18)");
    halo.addColorStop(1,"rgba(195,188,254,0)");
    g.fillStyle=halo; g.fillRect(x-size*2.1,y-size*2.1,size*4.2,size*4.2);
    g.beginPath(); g.moveTo(x,y-size);
    g.quadraticCurveTo(x+.08*size,y-.11*size,x+.73*size,y);
    g.quadraticCurveTo(x+.08*size,y+.11*size,x,y+size);
    g.quadraticCurveTo(x-.08*size,y+.11*size,x-.73*size,y);
    g.quadraticCurveTo(x-.08*size,y-.11*size,x,y-size);
    g.fillStyle=highlight; g.fill();
  }

  function draw(age, current) {
    g.clearRect(0,0,width,height);
    if (!width || !height) return;
    const r=Math.min(width*.255,height*.33), cx=width*.57, cy=height*.57;
    const level=current ? Math.min(1,Math.sqrt(current.level)*1.4) : 0;
    const phase=current ? current.time * 2.9 : 0;
    const strands=width<220 ? 15 : 24;
    const stepCount=width<220 ? 52 : 88;

    // Translucent folded strands. The stationary silhouette is retained between voiced syllables.
    g.save(); g.translate(cx,cy); g.rotate(-.19); g.scale(r,r);
    const ink=g.createLinearGradient(-1.57,0,1.57,0);
    ink.addColorStop(0,"rgba(158,192,247,.05)");
    ink.addColorStop(.17,inkColor); ink.addColorStop(.39,highlight);
    ink.addColorStop(.56,inkColor); ink.addColorStop(.75,highlight);
    ink.addColorStop(.88,"#c2b5e8"); ink.addColorStop(1,"rgba(179,164,238,.10)");
    g.strokeStyle=ink;
    for (let j=0;j<strands;j++) {
      const v=j/(strands-1)*2-1;
      const angle=(v+1)*Math.PI*.89-.6;
      g.beginPath();
      for (let i=0;i<=stepCount;i++) {
        const t=i/stepCount*2-1;
        const spread=Math.max(0,1-t*t);
        const arch=Math.pow(spread,.78);
        const depth=angle+2.85*t;
        const wave=level*(.25*Math.sin(5.5*t+phase+v*.8)+.13*Math.cos(3.3*t-phase*.6));
        const x=1.61*t+arch*(.21*Math.cos(depth)+.07*wave);
        const y=arch*(.59*Math.sin(depth)+.21*Math.sin(4*t+.7)+wave)-.17*t;
        if (i===0) g.moveTo(x,y); else g.lineTo(x,y);
      }
      g.globalAlpha=.29+.49*Math.pow(.5+.5*Math.cos(angle-.8),2);
      g.lineWidth=(j===0 || j===strands-1 ? 1.35 : .8)/r;
      g.stroke();
    }
    g.restore();

    // A single descending star touches the upper fold, then leaves a brief ring.
    const fall=Math.min(1,Math.max(0,age/790)), travel=1-fall*fall;
    const impactX=cx+.27*r, impactY=cy-.58*r;
    const x=impactX+travel*.34*r, y=impactY-travel*(impactY+15);
    if (fall < 1) {
      const tail=g.createLinearGradient(x,y-44,x,y);
      tail.addColorStop(0,"rgba(227,225,255,0)"); tail.addColorStop(1,"rgba(244,240,255,.82)");
      g.beginPath();g.moveTo(x+8,y-44);g.quadraticCurveTo(x+2,y-17,x,y);
      g.strokeStyle=tail;g.lineWidth=1;g.stroke();
    }
    const ripple=(age-790)/550;
    if (ripple>0 && ripple<1) {
      g.save();g.translate(impactX,impactY+3);g.rotate(-.17);
      g.beginPath();g.ellipse(0,0,r*(.08+.66*ripple),r*(.03+.16*ripple),0,0,2*Math.PI);
      g.strokeStyle="rgba(222,218,255,"+(.65*(1-ripple)**2)+")";g.lineWidth=1;g.stroke();g.restore();
    }
    sparkle(x,y,Math.min(14,Math.max(6,r*.105))*(1+.24*level));
  }

  function tick(now) {
    frame=0;
    if (document.hidden || !visible.size) return;
    const still=reduced();
    const age=still ? Infinity : now-entered;
    const current=still ? null : signal();
    const moving=age<1340 || current!==null;
    if (!moving || now-lastDraw>=28) {
      if (visible.has(canvas)) draw(age,current);
      indicate(current);
      lastDraw=now;
    }
    if (moving) frame=requestAnimationFrame(tick);
  }
  function wake() {
    if (!frame && !document.hidden && visible.size) frame=requestAnimationFrame(tick);
  }
  function resize() {
    width=canvas.clientWidth;height=canvas.clientHeight;
    const scale=Math.min(window.devicePixelRatio || 1,2);
    canvas.width=Math.round(width*scale);canvas.height=Math.round(height*scale);
    g.setTransform(scale,0,0,scale,0,0);
    lastDraw=-Infinity;wake();
  }
  function visibility() {
    if (document.hidden || !visible.size) {
      cancelAnimationFrame(frame);frame=0;
      indicate(null);
      if (reading) {reading.abort();reading=null;readTried=false;}
    } else {lastDraw=-Infinity;wake();}
  }
  const observer=new IntersectionObserver(entries=>{
    for (const entry of entries) {
      if (entry.isIntersecting) visible.add(entry.target);
      else visible.delete(entry.target);
    }
    visibility();
  });
  for (const target of [canvas,...indicators]) observer.observe(target);
  new ResizeObserver(resize).observe(canvas);
  document.addEventListener("visibilitychange",visibility);
  function updateAppearance() {
    readPalette();
    if (reduced() && reading) {reading.abort();reading=null;readTried=false;}
    lastDraw = -Infinity;
    wake();
  }
  window.addEventListener("studioappearancechange",updateAppearance);
  function bind(audio) {
    audio.addEventListener("playing",()=>{
      if (media!==audio || sourceUrl!==audio.currentSrc) forgetAudio();
      media=audio;sourceUrl=audio.currentSrc;wake();
    });
    for (const event of ["pause","ended","emptied","volumechange","seeked","waiting"]) {
      audio.addEventListener(event,()=>{
        if (media!==audio) return;
        if (event==="emptied" || event==="ended") forgetAudio();
        wake();
      });
    }
  }
  resize();
  return {bind,wake,reset(){forgetAudio();wake();}};
}
