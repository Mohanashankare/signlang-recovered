/**
 * result.js
 * ---------
 * Reads the prediction result stashed in sessionStorage by upload.js or
 * webcam.js, and renders it: recognized text, confidence, processing time,
 * plus audio play/download and text download actions.
 */

(function () {
  const raw = sessionStorage.getItem("signalhand_result");
  const emptyState = document.getElementById("emptyState");
  const resultState = document.getElementById("resultState");

  if (!raw) {
    emptyState.style.display = "block";
    return;
  }

  let data;
  try {
    data = JSON.parse(raw);
  } catch (e) {
    emptyState.style.display = "block";
    return;
  }

  resultState.style.display = "block";

  const recognizedText = document.getElementById("recognizedText");
  const confidenceLabel = document.getElementById("confidenceLabel");
  const confidenceBar = document.getElementById("confidenceBar");
  const processingTime = document.getElementById("processingTime");
  const confidenceStat = document.getElementById("confidenceStat");
  const sourceStat = document.getElementById("sourceStat");
  const audioPlayer = document.getElementById("audioPlayer");
  const playAudioBtn = document.getElementById("playAudioBtn");
  const downloadAudioBtn = document.getElementById("downloadAudioBtn");
  const downloadTextBtn = document.getElementById("downloadTextBtn");
  const demoBadgeWrap = document.getElementById("demoBadgeWrap");

  recognizedText.textContent = data.text || "—";
  confidenceLabel.textContent = `${data.confidence}%`;
  confidenceStat.textContent = `${data.confidence}%`;
  confidenceBar.style.width = `${data.confidence}%`;
  processingTime.textContent = SignalUtils.formatSeconds(data.processing_time);
  sourceStat.textContent = data.video_url ? "Uploaded video" : "Live webcam";

  if (data.audio_url) {
    audioPlayer.src = data.audio_url;
    downloadAudioBtn.href = data.audio_url;
    downloadAudioBtn.setAttribute("download", "signalhand-translation.mp3");
  } else {
    playAudioBtn.disabled = true;
    downloadAudioBtn.classList.add("disabled");
    downloadAudioBtn.removeAttribute("href");
    if (data.audio_warning) {
      const warn = document.createElement("p");
      warn.style.cssText = "color: var(--muted); font-size: 0.82rem; margin-top: -0.5rem;";
      warn.textContent = data.audio_warning;
      document.getElementById("audioPlayer").insertAdjacentElement("afterend", warn);
    }
  }

  playAudioBtn.addEventListener("click", () => {
    audioPlayer.play().catch(() => {});
  });

  downloadTextBtn.addEventListener("click", () => {
    const content = [
      "SignalHand — Sign Language Translation Result",
      "-----------------------------------------------",
      `Recognized Text: ${data.text}`,
      `Confidence Score: ${data.confidence}%`,
      `Processing Time: ${data.processing_time}s`,
      `Source: ${data.video_url ? "Uploaded video" : "Live webcam"}`,
    ].join("\n");
    SignalUtils.downloadTextFile("signalhand-result.txt", content);
  });

  // Optional: surface demo-mode notice by checking the health endpoint.
  fetch("/api/health")
    .then((r) => r.json())
    .then((h) => {
      if (h.mode === "demo-mode") demoBadgeWrap.style.display = "block";
    })
    .catch(() => {});

  // Auto-play once, softly -- browsers may block this without user gesture,
  // which is fine; the Play Audio button always works.
  audioPlayer.play().catch(() => {});
})();
