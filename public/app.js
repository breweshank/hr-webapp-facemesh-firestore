// app.js - FaceMesh + PPG extraction + Firestore save (compat SDK)
// IMPORTANT: Replace FIREBASE_CONFIG with your Firebase project config object
const firebaseConfig = {
  apiKey: "AIzaSyA-CLrUQvF2nAHUSCnVHL1G1OrM9zOYOeM",
  authDomain: "hr-webapp-7f9cb.firebaseapp.com",
  projectId: "hr-webapp-7f9cb",
  storageBucket: "hr-webapp-7f9cb.firebasestorage.app",
  messagingSenderId: "818573350268",
  appId: "1:818573350268:web:25bb4f48762e4d2f9b80f9",
  measurementId: "G-5J6GSD51B8"
};

// Firebase init (compat)
firebase.initializeApp(firebaseConfig);;
const db = firebase.firestore();

// DOM
const video = document.getElementById('video');
const overlay = document.getElementById('overlay');
const plot = document.getElementById('plot');
const bpmEl = document.getElementById('bpm');
const sqEl = document.getElementById('sq');
const fpsEl = document.getElementById('fps');
const startBtn = document.getElementById('startBtn');
const stopBtn = document.getElementById('stopBtn');

let ctxOverlay, ctxPlot;
let capCanvas, capCtx;
let running = false;
let lastTs = 0, fpsSamples = [];

// signal buffer params
const bufferSec = 20;
const targetFps = 30;
const N = bufferSec * targetFps;
let signal = new Float32Array(N).fill(0);
let sigIndex = 0;
let samples = 0;
let roiBox = null;

// Setup FaceMesh
const faceMesh = new FaceMesh({
  locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/face_mesh/${file}`
});
faceMesh.setOptions({ maxNumFaces:1, refineLandmarks:true, minDetectionConfidence:0.5, minTrackingConfidence:0.5 });
faceMesh.onResults(onResults);

let camera = null;

async function start() {
  if (running) return;
  // Request camera stream (we'll use camera_utils to feed FaceMesh)
  const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 }, audio: false });
  video.srcObject = stream;
  await video.play();

  overlay.width = video.videoWidth;
  overlay.height = video.videoHeight;
  plot.width = plot.clientWidth;
  plot.height = plot.clientHeight;

  ctxOverlay = overlay.getContext('2d');
  ctxPlot = plot.getContext('2d');

  capCanvas = document.createElement('canvas');
  capCanvas.width = video.videoWidth;
  capCanvas.height = video.videoHeight;
  capCtx = capCanvas.getContext('2d');

  // Start mediapipe camera helper
  camera = new Camera(video, {
    onFrame: async () => { await faceMesh.send({image: video}); },
    width: video.videoWidth,
    height: video.videoHeight
  });

  running = true;
  startBtn.disabled = true;
  stopBtn.disabled = false;
  camera.start();
  loop();
}

function stop() {
  running = false;
  startBtn.disabled = false;
  stopBtn.disabled = true;
  if (camera) camera.stop();
  if (video.srcObject) video.srcObject.getTracks().forEach(t=>t.stop());
}

// FaceMesh results: compute ROI (forehead) and draw
function onResults(results) {
  if (!ctxOverlay) return;
  ctxOverlay.clearRect(0,0,overlay.width, overlay.height);
  roiBox = null;
  if (results.multiFaceLandmarks && results.multiFaceLandmarks.length > 0) {
    const lm = results.multiFaceLandmarks[0];
    // Landmark indices: use forehead-ish point (151) and nearby to form a small box
    const p = lm[151];
    const x = p.x * overlay.width;
    const y = p.y * overlay.height;
    const roiW = overlay.width * 0.16;
    const roiH = overlay.height * 0.08;
    const roiX = x - roiW/2;
    const roiY = y - roiH/2;
    roiBox = {x: Math.max(0, roiX), y: Math.max(0, roiY), w: Math.min(overlay.width-1, roiW), h: Math.min(overlay.height-1, roiH)};

    // Draw rectangle
    ctxOverlay.strokeStyle = 'rgba(0,255,120,0.95)';
    ctxOverlay.lineWidth = 2;
    ctxOverlay.strokeRect(roiBox.x, roiBox.y, roiBox.w, roiBox.h);
  }
}

// Main loop: capture frame, extract green mean from ROI, push to buffer, estimate BPM periodically
function loop(t) {
  if (!running) return;
  requestAnimationFrame(loop);

  // FPS calc
  if (lastTs) {
    const dt = (t-lastTs)/1000;
    if (dt>0) {
      const f = 1/dt;
      fpsSamples.push(f); if (fpsSamples.length>30) fpsSamples.shift();
      const avg = fpsSamples.reduce((a,b)=>a+b,0)/fpsSamples.length;
      fpsEl.textContent = avg.toFixed(1);
    }
  }
  lastTs = t;

  // draw video to offscreen
  capCtx.drawImage(video, 0, 0, capCanvas.width, capCanvas.height);

  if (roiBox) {
    // clamp integers
    const x = Math.max(0, Math.floor(roiBox.x));
    const y = Math.max(0, Math.floor(roiBox.y));
    const w = Math.max(2, Math.floor(roiBox.w));
    const h = Math.max(2, Math.floor(roiBox.h));

    try {
      const id = capCtx.getImageData(x,y,w,h).data;
      let gsum = 0, count = 0;
      for (let i=0;i<id.length;i+=4){ gsum += id[i+1]; count++; }
      const gavg = gsum/count;
      signal[sigIndex] = gavg;
      sigIndex = (sigIndex+1)%N;
      samples = Math.min(samples+1, N);
    } catch(e){ /*sometimes reading outside causes errors; ignore*/ }
  }

  drawPlot(signal, sigIndex, samples);

  if (samples >= Math.floor(N*0.5)) {
    const est = estimateBPM(signal, sigIndex, samples, targetFps);
    if (est.bpm) {
      bpmEl.textContent = est.bpm.toFixed(0);
    } else bpmEl.textContent = '--';
    sqEl.textContent = est.quality.toFixed(2);

    // Save reasonable measurements to Firestore (quality threshold)
    if (est.bpm && est.quality > 0.25) {
      saveMeasurement(est.bpm, est.quality).catch(err=>console.warn('save error',err));
    }
  }
}

// Simple detrend + FFT-based BPM estimator (similar to earlier)
function detrend(arr){
  const out = new Float32Array(arr.length);
  const mean = arr.reduce((a,b)=>a+b,0)/arr.length;
  for (let i=0;i<arr.length;i++) out[i]=arr[i]-mean;
  const win = Math.max(5, Math.floor(arr.length*0.04));
  let acc=0;
  for (let i=0;i<arr.length;i++){
    acc += out[i];
    if (i>=win) acc -= out[i-win];
    const ma = i>=win-1 ? acc/win : out[i];
    out[i] = out[i] - ma;
  }
  return out;
}
function hann(N){ const w=new Float32Array(N); for(let n=0;n<N;n++) w[n]=0.5*(1-Math.cos(2*Math.PI*n/(N-1))); return w; }

function estimateBPM(buf, head, count, fs){
  const L = Math.min(count, buf.length);
  const tmp = new Float32Array(L);
  let idx = head - L; if (idx<0) idx += buf.length;
  for (let i=0;i<L;i++) tmp[i]=buf[(idx+i)%buf.length];
  const x = detrend(tmp);
  const w = hann(x.length); for(let i=0;i<x.length;i++) x[i]*=w[i];
  const pow2 = 1<<Math.ceil(Math.log2(x.length));
  const zr = new Float64Array(pow2); const zi = new Float64Array(pow2);
  for (let i=0;i<x.length;i++) zr[i]=x[i];
  fft(zr,zi);
  const freqs = []; const mags = [];
  for (let k=1;k<=pow2/2;k++){ const f=(k*fs)/pow2; freqs.push(f); mags.push(Math.hypot(zr[k],zi[k])); }
  const fLo=0.7, fHi=3.0;
  let best={bpm:null, mag:0}; let total=0;
  for (let i=0;i<freqs.length;i++){ const f=freqs[i], m=mags[i]; if(f>=fLo && f<=fHi){ total+=m; if(m>best.mag){best.mag=m; best.bpm=f*60;} } }
  const quality = total>0 ? Math.max(0, Math.min(1, best.mag/(total+1e-9))) : 0;
  return {bpm: best.bpm, quality};
}

// In-place FFT (Cooley-Tukey radix-2)
function fft(re, im){
  const n=re.length; let j=0;
  for(let i=0;i<n;i++){
    if(i<j){ let tr=re[i]; re[i]=re[j]; re[j]=tr; tr=im[i]; im[i]=im[j]; im[j]=tr; }
    let m=n>>1; while(m>=1 && j>=m){ j-=m; m>>=1;} j+=m;
  }
  for(let size=2; size<=n; size<<=1){
    const half=size>>1; const theta=-2*Math.PI/size; const wpr=Math.cos(theta); const wpi=Math.sin(theta);
    for(let start=0; start<n; start+=size){
      let wr=1, wi=0;
      for(let k=0;k<half;k++){
        const i=start+k, idx=i+half;
        const tr = wr*re[idx] - wi*im[idx];
        const ti = wr*im[idx] + wi*re[idx];
        re[idx] = re[i] - tr; im[idx] = im[i] - ti;
        re[i] += tr; im[i] += ti;
        const tmp = wr; wr = wr*wpr - wi*wpi; wi = tmp*wpi + wi*wpr;
      }
    }
  }
}

function drawPlot(buf, head, count){
  const w=plot.width, h=plot.height; ctxPlot.clearRect(0,0,w,h);
  const L = Math.min(count, buf.length); if(L<2) return;
  const x = new Float32Array(L); let idx = head - L; if(idx<0) idx+=buf.length;
  let min=Infinity, max=-Infinity;
  for(let i=0;i<L;i++){ const v=buf[(idx+i)%buf.length]; x[i]=v; if(v<min) min=v; if(v>max) max=v; }
  const margin = (max-min)*0.1 + 1e-6; min-=margin; max+=margin;
  ctxPlot.lineWidth = 2; ctxPlot.beginPath();
  for(let i=0;i<L;i++){ const px = (i/(L-1))*w; const py = h - ((x[i]-min)/(max-min))*h; if(i===0) ctxPlot.moveTo(px,py); else ctxPlot.lineTo(px,py); }
  ctxPlot.stroke();
}

// Save to Firestore
async function saveMeasurement(bpm, quality){
  try {
    const doc = await db.collection('measurements').add({
      bpm: Math.round(bpm),
      quality: Number(quality.toFixed(3)),
      timestamp: firebase.firestore.FieldValue.serverTimestamp()
    });
    console.log('Saved measurement:', doc.id);
  } catch (e){ console.warn('Failed saving', e); }
}

// Controls
startBtn.addEventListener('click', start);
stopBtn.addEventListener('click', stop);
