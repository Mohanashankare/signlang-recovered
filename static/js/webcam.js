/**
 * webcam.js
 * ---------
 * Handles the "Live Webcam" dashboard: requesting camera access, streaming
 * frames to the backend for hand-landmark tracking + buffering, showing
 * the annotated (landmark-drawn) feed, and finalizing a prediction from
 * the buffered sequence.
 *
 * Flow:
 *   1. Start Camera  -> live preview with landmarks (no recording yet)
 *   2. Predict click -> 3-2-1 countdown -> fresh session -> records 30 frames
 *   3. Buffer full   -> prediction is finalized automatically
 */

(function () {
  const video = document.getElementById("webcamVideo");
  const canvas = document.getElementById("overlayCanvas");
  const camPlaceholder = document.getElementById("camPlaceholder");
  const ctx = canvas.getContext("2d");

  const camToggleBtn = document.getElementById("camToggleBtn");
  const startBtn = document.getElementById("startBtn");
  const resetBtn = document.getElementById("resetBtn");
  const camAlert = document.getElementById("camAlert");
  const statusStrip = document.getElementById("statusStrip");
  const statusText = document.getElementById("statusText");
  const bufferCount = document.getElementById("bufferCount");
  const bufferBar = document.getElementById("bufferBar");
  const loadingOverlay = document.getElementById("loadingOverlay");
  const bufferState = document.getElementById("bufferState");

  const FRAME_INTERVAL_MS = 220; // ~4.5 fps to backend, gentle on CPU
  const SEQUENCE_LENGTH = 30;
  const COUNTDOWN_SECONDS = 3; // time to get ready after clicking Predict

  let stream = null;
  let sessionId = null;
  let captureTimer = null;
  let sending = false; // simple back-pressure guard
  let recording = false; // true only while the 30 frames are being collected
  let finalizing = false; // true while waiting for the prediction result

  // ---------------------------------------------------------------------
  // Countdown overlay (created in JS so no HTML change is required)
  // ---------------------------------------------------------------------
  const countdownEl = document.createElement("div");
  countdownEl.style.cssText =
    "position:absolute;inset:0;display:none;align-items:center;justify-content:center;" +
    "font-size:6rem;font-weight:700;color:#fff;background:rgba(0,0,0,.35);" +
    "z-index:5;pointer-events:none;text-align:center;";
  if (canvas.parentElement) {
    if (getComputedStyle(canvas.parentElement).position === "static") {
      canvas.parentElement.style.position = "relative";
    }
    canvas.parentElement.appendChild(countdownEl);
  }

  // ---------------------------------------------------------------------
  // Layout fix: show ONE picture (canvas drawn on top of the video) and
  // hide the "Camera is off" box while the camera is running.
  // ---------------------------------------------------------------------
  const wrap = canvas.parentElement;
  const layoutStyle = document.createElement("style");
  layoutStyle.textContent = `
    #${wrap.id || "camWrap"} { position: relative; max-width: 480px; margin: 0 auto; }
    #webcamVideo { width: 100%; height: auto; display: block; }
    #overlayCanvas { position: absolute; top: 0; left: 0; width: 100%; height: 100%; }
    #camPlaceholder { min-height: 240px; }
    .cam-on #camPlaceholder { display: none !important; }
  `;
  if (!wrap.id) wrap.id = "camWrap";
  document.head.appendChild(layoutStyle);

  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

  function setStatus(text, live) {
    statusText.textContent = text;
    statusStrip.classList.toggle("live", !!live);
  }

  function hideCountdown() {
    countdownEl.style.display = "none";
    countdownEl.style.fontSize = "6rem";
  }

  // ---------------------------------------------------------------------
  // Camera start / stop
  // ---------------------------------------------------------------------
  async function startCamera() {
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480 },
        audio: false,
      });
    } catch (err) {
      console.error("getUserMedia failed:", err.name, err.message);

      // Some webcams don't support the exact 640x480 request — retry with
      // no constraints before giving up.
      if (err.name === "OverconstrainedError") {
        try {
          stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
        } catch (err2) {
          console.error("getUserMedia retry failed:", err2.name, err2.message);
          SignalUtils.showAlert(camAlert, "Your camera doesn't support the requested video settings.");
          return;
        }
      } else {
        let msg = "Could not access your webcam. Please grant camera permission and try again.";
        if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError") {
          msg =
            "Camera permission is blocked for this site. Click the camera/lock icon in the address bar, allow camera access, then reload the page.";
        } else if (err.name === "NotFoundError" || err.name === "DevicesNotFoundError") {
          msg = "No camera was found on this device. Connect a webcam and try again.";
        } else if (err.name === "NotReadableError" || err.name === "TrackStartError") {
          msg = "Your camera is already in use by another app or browser tab. Close it there and try again.";
        } else if (err.name === "SecurityError") {
          msg = "Camera access is blocked because this page isn't loaded over HTTPS or localhost.";
        }
        SignalUtils.showAlert(camAlert, msg);
        return;
      }
    }

    video.srcObject = stream;
    wrap.classList.add("cam-on");
    camPlaceholder.style.display = "none";
    video.style.display = "block";
    canvas.style.display = "block";

    await video.play();
    canvas.width = video.videoWidth || 640;
    canvas.height = video.videoHeight || 480;

    // Start a backend session. At this point it is only used for the live
    // landmark preview; a fresh session is created when recording begins.
    const res = await fetch("/api/webcam/start", { method: "POST" });
    const data = await res.json();
    sessionId = data.session_id;

    SignalUtils.hideAlert(camAlert);
    setStatus("Camera live — click Predict when ready", true);
    camToggleBtn.innerHTML = '<i class="bi bi-camera-video-off"></i> Stop Camera';
    startBtn.disabled = false;

    captureTimer = setInterval(captureAndSendFrame, FRAME_INTERVAL_MS);
  }

  function stopCamera() {
    clearInterval(captureTimer);
    captureTimer = null;

    if (stream) {
      stream.getTracks().forEach((t) => t.stop());
      stream = null;
    }

    recording = false;
    finalizing = false;
    hideCountdown();

    wrap.classList.remove("cam-on");
    video.style.display = "none";
    canvas.style.display = "none";
    camPlaceholder.style.display = "flex";
    camToggleBtn.innerHTML = '<i class="bi bi-camera-video"></i> Start Camera';
    camToggleBtn.disabled = false;
    setStatus("Camera not started", false);
    startBtn.disabled = true;
    sessionId = null;
    updateBufferUI(0);
  }

  function updateBufferUI(count) {
    const clamped = Math.min(count, SEQUENCE_LENGTH);
    bufferCount.textContent = `${clamped} / ${SEQUENCE_LENGTH}`;
    bufferBar.style.width = `${(clamped / SEQUENCE_LENGTH) * 100}%`;
  }

  // ---------------------------------------------------------------------
  // Frame capture (runs continuously while the camera is on)
  // ---------------------------------------------------------------------
  async function captureAndSendFrame() {
    if (sending || finalizing || !sessionId || video.readyState < 2) return;
    sending = true;

    // Remember which session this frame belongs to, so a late response from
    // an old session can't corrupt the new recording.
    const frameSession = sessionId;

    // Grab the raw frame from the <video> onto an offscreen canvas before
    // sending, then draw the *annotated* result (with landmarks) back onto
    // the visible canvas.
    const tmp = document.createElement("canvas");
    tmp.width = video.videoWidth;
    tmp.height = video.videoHeight;
    tmp.getContext("2d").drawImage(video, 0, 0, tmp.width, tmp.height);
    const frameData = tmp.toDataURL("image/jpeg", 0.7);

    try {
      const res = await fetch("/api/predict/frame", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: frameSession, frame: frameData }),
      });
      const data = await res.json();

      // Ignore the response if the session changed or the camera was stopped.
      if (data.success && frameSession === sessionId && stream) {
        if (recording) {
          updateBufferUI(data.frames_buffered);
          setStatus(
            data.hand_detected
              ? "Recording — hand detected"
              : "Recording — show your hands",
            true
          );

          // Buffer full -> finalize automatically
          if (data.frames_buffered >= SEQUENCE_LENGTH) {
            recording = false;
            finalizePrediction();
          }
        } else if (!finalizing) {
          setStatus(
            data.hand_detected
              ? "Hand detected — click Predict when ready"
              : "Camera live — show your hands",
            true
          );
        }

        const img = new Image();
        img.onload = () => ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
        img.src = data.annotated_frame;
      }
    } catch (err) {
      // Silently skip a dropped frame; the interval will try again shortly.
    } finally {
      sending = false;
    }
  }

  // ---------------------------------------------------------------------
  // Predict button: countdown -> fresh session -> record 30 frames
  // ---------------------------------------------------------------------
  async function startRecording() {
    if (!stream || recording || finalizing) return;

    startBtn.disabled = true;
    camToggleBtn.disabled = true;
    SignalUtils.hideAlert(camAlert);

    // 1. Countdown so the person has time to get into position
    countdownEl.style.display = "flex";
    for (let i = COUNTDOWN_SECONDS; i > 0; i--) {
      if (!stream) return; // camera was stopped during countdown
      countdownEl.textContent = i;
      setStatus(`Get ready… ${i}`, true);
      await sleep(1000);
    }

    if (!stream) return;
    countdownEl.style.fontSize = "3rem";
    countdownEl.textContent = "Sign now!";
    await sleep(600);
    hideCountdown();

    // 2. Fresh backend session = empty landmark buffer
    try {
      const res = await fetch("/api/webcam/start", { method: "POST" });
      const data = await res.json();
      sessionId = data.session_id;
    } catch (err) {
      SignalUtils.showAlert(camAlert, "Could not start recording. Please try again.");
      startBtn.disabled = false;
      camToggleBtn.disabled = false;
      return;
    }

    updateBufferUI(0);
    setStatus("Recording — perform your sign", true);
    recording = true;
  }

  // ---------------------------------------------------------------------
  // Finalize: send the buffered sequence for prediction
  // ---------------------------------------------------------------------
  async function finalizePrediction() {
    if (!sessionId || finalizing) return;

    finalizing = true;
    recording = false;
    startBtn.disabled = true;
    camToggleBtn.disabled = true;
    bufferState.style.display = "none";
    loadingOverlay.classList.add("active");

    try {
      const res = await fetch("/api/webcam/finalize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: sessionId }),
      });
      const data = await res.json();

      if (!data.success) {
        throw new Error(data.error || "Prediction failed.");
      }

      sessionStorage.setItem("signalhand_result", JSON.stringify(data));
      stopCamera();
      window.location.href = "/result";
    } catch (err) {
      loadingOverlay.classList.remove("active");
      bufferState.style.display = "block";
      SignalUtils.showAlert(camAlert, err.message || "Something went wrong while predicting.");

      // Let the user try again
      finalizing = false;
      recording = false;
      updateBufferUI(0);
      setStatus("Camera live — click Predict when ready", true);
      startBtn.disabled = !stream;
      camToggleBtn.disabled = false;
    }
  }

  // ---------------------------------------------------------------------
  // Event listeners
  // ---------------------------------------------------------------------
  camToggleBtn.addEventListener("click", () => {
    if (stream) {
      stopCamera();
    } else {
      startCamera();
    }
  });

  startBtn.addEventListener("click", startRecording);

  resetBtn.addEventListener("click", () => {
    stopCamera();
    SignalUtils.hideAlert(camAlert);
  });

  // Ensure the camera is released when leaving the page.
  window.addEventListener("beforeunload", () => {
    if (stream) stream.getTracks().forEach((t) => t.stop());
  });
})();