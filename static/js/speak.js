/**
 * speak.js
 * --------
 * Powers the "Speak" page: microphone-to-text (browser-native), sending
 * text to /api/text-to-sign, and animating a hand-skeleton avatar on a
 * <canvas> using the REAL recorded landmark frames returned by the
 * backend (from dataset/<word>/*.npy -- the same data used to train the
 * recognition model).
 */

(function () {
  const textInput = document.getElementById("textInput");
  const micBtn = document.getElementById("micBtn");
  const micStatus = document.getElementById("micStatus");
  const generateBtn = document.getElementById("generateBtn");
  const genAlert = document.getElementById("genAlert");
  const canvas = document.getElementById("avatarCanvas");
  const ctx = canvas.getContext("2d");
  const currentWordLabel = document.getElementById("currentWordLabel");
  const vocabList = document.getElementById("vocabList");

  // Same 21-point MediaPipe hand topology used in hand-art.js on the
  // homepage, so the avatar here is visually consistent with it.
  const CONNECTIONS = [
    [0, 1], [1, 2], [2, 3], [3, 4],
    [0, 5], [5, 6], [6, 7], [7, 8],
    [5, 9], [9, 10], [10, 11], [11, 12],
    [9, 13], [13, 14], [14, 15], [15, 16],
    [13, 17], [17, 18], [18, 19], [19, 20],
    [0, 17],
  ];

  const FRAME_MS = 90; // playback speed per frame (~11 fps -- clear to watch)
  let playToken = 0;   // increments to cancel in-flight playback loops

  // ---- Canvas drawing ----------------------------------------------------

  function clearCanvas() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
  }

  function drawHand(points, color) {
    // points: array of 21 [x, y] pairs, normalized 0-1 (MediaPipe convention)
    const W = canvas.width, H = canvas.height;
    const toXY = ([x, y]) => [x * W, y * H];

    ctx.strokeStyle = color;
    ctx.lineWidth = 1.6;
    ctx.globalAlpha = 0.6;
    CONNECTIONS.forEach(([a, b]) => {
      const [x1, y1] = toXY(points[a]);
      const [x2, y2] = toXY(points[b]);
      // Skip drawing a hand that's all zeros (not detected in that frame).
      if (x1 === 0 && y1 === 0 && x2 === 0 && y2 === 0) return;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
    });

    ctx.globalAlpha = 1;
    ctx.fillStyle = color;
    points.forEach(([x, y], i) => {
      if (x === 0 && y === 0) return;
      const [px, py] = toXY([x, y]);
      ctx.beginPath();
      ctx.arc(px, py, i === 0 ? 5 : 3.2, 0, Math.PI * 2);
      ctx.fill();
    });
  }

  function drawFrame(frame) {
    clearCanvas();
    // frame = [hand0_points, hand1_points], each 21 [x,y] pairs
    drawHand(frame[0], "#2DD4BF");
    drawHand(frame[1], "#F5A524");
  }

  function drawIdle() {
    clearCanvas();
    ctx.fillStyle = "#5B6578";
    ctx.font = "14px Calibri, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Avatar will appear here", canvas.width / 2, canvas.height / 2);
  }

  // ---- Playback sequencing -----------------------------------------------

  function sleep(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
  }

  async function playClips(clips) {
    const myToken = ++playToken; // invalidate any previous in-flight playback

    for (const clip of clips) {
      if (myToken !== playToken) return; // a newer Generate click superseded this run

      if (!clip.found || !clip.frames || clip.frames.length === 0) {
        currentWordLabel.innerHTML = `<span style="color: var(--signal-amber);">"${clip.label}"</span> \u2014 not yet in trained vocabulary`;
        drawIdle();
        await sleep(700);
        continue;
      }

      currentWordLabel.textContent = clip.label;
      for (const frame of clip.frames) {
        if (myToken !== playToken) return;
        drawFrame(frame);
        await sleep(FRAME_MS);
      }
      await sleep(150); // brief pause between signs
    }

    if (myToken === playToken) {
      currentWordLabel.textContent = "Done.";
    }
  }

  // ---- Vocabulary badges ---------------------------------------------------

  async function loadVocabList() {
    try {
      const res = await fetch("/api/vocabulary");
      const data = await res.json();
      if (data.success && data.words.length) {
        vocabList.innerHTML = data.words
          .map((w) => `<span class="badge-demo" style="color: var(--signal-teal); border-color: rgba(45,212,191,0.3); background: rgba(45,212,191,0.08);">${w}</span>`)
          .join("");
      } else {
        vocabList.innerHTML = '<span class="small-note">No trained vocabulary yet \u2014 add examples via the Teach page first.</span>';
      }
    } catch (e) {
      vocabList.innerHTML = '';
    }
  }

  // ---- Generate button -----------------------------------------------------

  generateBtn.addEventListener("click", async () => {
    const text = textInput.value.trim();
    if (!text) return;

    SignalUtils.hideAlert(genAlert);
    generateBtn.disabled = true;
    currentWordLabel.textContent = "Loading\u2026";

    try {
      const res = await fetch("/api/text-to-sign", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });
      const data = await res.json();

      if (!data.success) {
        throw new Error(data.error || "Could not generate sign avatar.");
      }

      await playClips(data.clips);
    } catch (err) {
      SignalUtils.showAlert(genAlert, err.message || "Something went wrong.");
      currentWordLabel.textContent = "Waiting to start\u2026";
      drawIdle();
    } finally {
      generateBtn.disabled = false;
    }
  });

  // ---- Microphone (browser-native speech recognition) ---------------------

  const SpeechRecognitionCtor = window.SpeechRecognition || window.webkitSpeechRecognition;
  let recognizer = null;

  if (SpeechRecognitionCtor) {
    recognizer = new SpeechRecognitionCtor();
    recognizer.lang = "en-IN";
    recognizer.interimResults = false;
    recognizer.maxAlternatives = 1;

    recognizer.onstart = () => {
      micStatus.classList.add("live");
      micStatus.querySelector("span:last-child").textContent = "Listening\u2026 speak now";
    };
    recognizer.onerror = () => {
      micStatus.classList.remove("live");
      micStatus.querySelector("span:last-child").textContent = "Microphone error \u2014 try typing instead";
    };
    recognizer.onend = () => {
      micStatus.classList.remove("live");
      micStatus.querySelector("span:last-child").textContent = "Microphone not active";
    };
    recognizer.onresult = (event) => {
      const transcript = event.results[0][0].transcript;
      textInput.value = transcript;
    };

    micBtn.addEventListener("click", () => {
      try {
        recognizer.start();
      } catch (e) {
        // Already running; ignore.
      }
    });
  } else {
    micBtn.disabled = true;
    micBtn.title = "Speech recognition isn't supported in this browser \u2014 try Chrome.";
  }

  drawIdle();
  loadVocabList();
})();
