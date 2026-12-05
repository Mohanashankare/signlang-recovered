/**
 * upload.js
 * ---------
 * Handles the "Upload Video" dashboard: file selection/drag-drop, preview,
 * calling POST /api/predict/video, and handing the result off to the
 * result page via sessionStorage.
 */

(function () {
  const dropzone = document.getElementById("dropzone");
  const videoInput = document.getElementById("videoInput");
  const previewWrap = document.getElementById("previewWrap");
  const videoPreview = document.getElementById("videoPreview");
  const startBtn = document.getElementById("startBtn");
  const resetBtn = document.getElementById("resetBtn");
  const fileAlert = document.getElementById("fileAlert");
  const loadingOverlay = document.getElementById("loadingOverlay");
  const idleState = document.getElementById("idleState");
  const loadingText = document.getElementById("loadingText");

  let selectedFile = null;

  const loadingMessages = [
    "EXTRACTING FRAMES…",
    "DETECTING HAND LANDMARKS…",
    "BUILDING SEQUENCE…",
    "RUNNING LSTM MODEL…",
    "GENERATING SPEECH…",
  ];
  let loadingInterval = null;

  function startLoadingCycle() {
    let i = 0;
    loadingText.textContent = loadingMessages[0];
    loadingInterval = setInterval(() => {
      i = (i + 1) % loadingMessages.length;
      loadingText.textContent = loadingMessages[i];
    }, 900);
  }

  function stopLoadingCycle() {
    clearInterval(loadingInterval);
  }

  function setFile(file) {
    if (!file) return;
    const allowed = ["mp4", "avi", "mov", "mkv", "webm"];
    const ext = file.name.split(".").pop().toLowerCase();

    if (!allowed.includes(ext)) {
      SignalUtils.showAlert(fileAlert, `Unsupported file type ".${ext}". Please choose an MP4, AVI, MOV, MKV, or WEBM file.`);
      return;
    }
    if (file.size > 100 * 1024 * 1024) {
      SignalUtils.showAlert(fileAlert, "File is larger than 100 MB. Please choose a smaller clip.");
      return;
    }

    SignalUtils.hideAlert(fileAlert);
    selectedFile = file;
    videoPreview.src = URL.createObjectURL(file);
    previewWrap.style.display = "block";
    startBtn.disabled = false;
  }

  dropzone.addEventListener("click", () => videoInput.click());
  dropzone.addEventListener("keypress", (e) => {
    if (e.key === "Enter" || e.key === " ") videoInput.click();
  });

  ["dragenter", "dragover"].forEach((evt) =>
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    })
  );
  ["dragleave", "drop"].forEach((evt) =>
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
    })
  );
  dropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer.files[0];
    setFile(file);
  });
  videoInput.addEventListener("change", (e) => setFile(e.target.files[0]));

  resetBtn.addEventListener("click", () => {
    selectedFile = null;
    videoInput.value = "";
    previewWrap.style.display = "none";
    videoPreview.src = "";
    startBtn.disabled = true;
    SignalUtils.hideAlert(fileAlert);
    loadingOverlay.classList.remove("active");
    idleState.style.display = "block";
  });

  startBtn.addEventListener("click", async () => {
    if (!selectedFile) return;

    startBtn.disabled = true;
    resetBtn.disabled = true;
    SignalUtils.hideAlert(fileAlert);
    idleState.style.display = "none";
    loadingOverlay.classList.add("active");
    startLoadingCycle();

    const formData = new FormData();
    formData.append("video", selectedFile);

    try {
      const response = await fetch("/api/predict/video", {
        method: "POST",
        body: formData,
      });
      const data = await response.json();

      if (!data.success) {
        throw new Error(data.error || "Prediction failed.");
      }

      sessionStorage.setItem("signalhand_result", JSON.stringify(data));
      window.location.href = "/result";
    } catch (err) {
      stopLoadingCycle();
      loadingOverlay.classList.remove("active");
      idleState.style.display = "block";
      SignalUtils.showAlert(fileAlert, err.message || "Something went wrong while processing your video.");
    } finally {
      startBtn.disabled = false;
      resetBtn.disabled = false;
    }
  });
})();
