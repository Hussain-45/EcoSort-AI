(() => {
  const STORAGE_KEY = "ecosort_session_stats_v1";
  const HISTORY_KEY = "ecosort_scan_history_v1";
  let stats = loadStats();
  let scanHistory = loadHistory();
  let selectedFile = null;
  let cameraStream = null;

  // DOM references
  const tabScannerBtn = document.getElementById("tabScannerBtn");
  const tabAnalyticsBtn = document.getElementById("tabAnalyticsBtn");
  const viewScanner = document.getElementById("viewScanner");
  const viewAnalytics = document.getElementById("viewAnalytics");
  const lowConfWarn = document.getElementById("lowConfWarn");
  const historyStrip = document.getElementById("historyStrip");
  const historyCount = document.getElementById("historyCount");

  const statusPill = document.getElementById("statusPill");
  const datasetMeta = document.getElementById("datasetMeta");
  const distChart = document.getElementById("distChart");

  const kpiTotal = document.getElementById("kpiTotal");
  const kpiRecyclable = document.getElementById("kpiRecyclable");
  const kpiCompost = document.getElementById("kpiCompost");
  const kpiDiversion = document.getElementById("kpiDiversion");
  const resetStatsBtn = document.getElementById("resetStatsBtn");

  const modeUploadBtn = document.getElementById("modeUploadBtn");
  const modeCameraBtn = document.getElementById("modeCameraBtn");
  const uploadPane = document.getElementById("uploadPane");
  const cameraPane = document.getElementById("cameraPane");

  const dropZone = document.getElementById("dropZone");
  const fileInput = document.getElementById("fileInput");
  const dropPlaceholder = document.getElementById("dropPlaceholder");
  const previewImg = document.getElementById("previewImg");
  const analyzeBtn = document.getElementById("analyzeBtn");
  const clearBtn = document.getElementById("clearBtn");

  const cameraVideo = document.getElementById("cameraVideo");
  const cameraCanvas = document.getElementById("cameraCanvas");
  const captureBtn = document.getElementById("captureBtn");
  const stopCamBtn = document.getElementById("stopCamBtn");

  const resultBadge = document.getElementById("resultBadge");
  const emptyState = document.getElementById("emptyState");
  const resultState = document.getElementById("resultState");
  const predTitle = document.getElementById("predTitle");
  const predConf = document.getElementById("predConf");
  const binBox = document.getElementById("binBox");
  const top3Bars = document.getElementById("top3Bars");
  const directivesList = document.getElementById("directivesList");
  const impactBox = document.getElementById("impactBox");

  function loadStats() {
    try {
      const saved = JSON.parse(localStorage.getItem(STORAGE_KEY));
      if (saved && typeof saved.total === "number") return saved;
    } catch (_) {}
    return { total: 0, recyclable: 0, compost: 0 };
  }

  function saveStats() {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(stats));
    renderStats();
  }

  function loadHistory() {
    try {
      const saved = JSON.parse(localStorage.getItem(HISTORY_KEY));
      if (Array.isArray(saved)) return saved;
    } catch (_) {}
    return [];
  }

  function saveHistory() {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(scanHistory.slice(0, 6)));
    renderHistory();
  }

  function renderHistory() {
    historyCount.textContent = `${scanHistory.length} recent`;
    if (!scanHistory.length) {
      historyStrip.innerHTML =
        '<div class="history-empty">No scans yet — classify an item above to build your session history.</div>';
      return;
    }
    historyStrip.innerHTML = scanHistory
      .map(
        (item) => `
      <div class="history-card">
        <div class="history-top">
          <span><span class="history-dot" style="background:${item.color};"></span>${item.title}</span>
          <span style="color:${item.color};">${item.confidence.toFixed(0)}%</span>
        </div>
        <div class="history-meta">${item.bin} · ${item.time}</div>
      </div>`
      )
      .join("");
  }

  function renderStats() {
    kpiTotal.textContent = stats.total;
    kpiRecyclable.textContent = stats.recyclable;
    kpiCompost.textContent = stats.compost;
    const rate = stats.total > 0 ? Math.round((stats.recyclable / stats.total) * 100) : 0;
    kpiDiversion.textContent = `${rate}%`;
  }

  async function loadBackendStats() {
    try {
      const res = await fetch("/api/stats");
      const data = await res.json();
      statusPill.textContent = data.model_loaded
        ? `🟢 ${data.status} · ${data.num_classes} Classes · ${data.device}`
        : `🟡 ${data.status}`;
      datasetMeta.textContent = `${data.total_images.toLocaleString()} images · ${data.num_classes} classes`;
      renderDistribution(data.distribution);
    } catch (err) {
      statusPill.textContent = "🔴 Backend Offline";
    }
  }

  function renderDistribution(items) {
    const maxCount = Math.max(...items.map((i) => i.count), 1);
    distChart.innerHTML = items
      .map(
        (item) => `
      <div class="dist-row">
        <span class="dist-name" title="${item.category}">${item.category}</span>
        <div class="dist-track">
          <div class="dist-fill" style="width:${(item.count / maxCount) * 100}%; background:${item.color};"></div>
        </div>
        <span class="dist-count">${item.count}</span>
      </div>`
      )
      .join("");
  }

  function showPreview(file) {
    selectedFile = file;
    const reader = new FileReader();
    reader.onload = (e) => {
      previewImg.src = e.target.result;
      previewImg.classList.remove("hidden");
      dropPlaceholder.classList.add("hidden");
      analyzeBtn.disabled = false;
    };
    reader.readAsDataURL(file);
  }

  function clearPreview() {
    selectedFile = null;
    fileInput.value = "";
    previewImg.src = "";
    previewImg.classList.add("hidden");
    dropPlaceholder.classList.remove("hidden");
    analyzeBtn.disabled = true;
  }

  function renderPrediction(data) {
    const { meta, confidence, top3 } = data;
    emptyState.classList.add("hidden");
    resultState.classList.remove("hidden");

    resultBadge.textContent = meta.recyclable ? "Recyclable / Divertible" : "Landfill / Special";
    lowConfWarn.classList.toggle("hidden", confidence >= 60);
    predTitle.textContent = meta.title;
    predConf.textContent = `${confidence.toFixed(1)}%`;
    binBox.textContent = `ROUTE TO: ${meta.bin}`;
    binBox.style.backgroundColor = meta.color;

    top3Bars.innerHTML = top3
      .map(
        (item) => `
      <div class="prob-row">
        <span class="dist-name">${item.class}</span>
        <div class="prob-track"><div class="prob-fill" style="width:${item.confidence}%;"></div></div>
        <span class="dist-count">${item.confidence.toFixed(1)}%</span>
      </div>`
      )
      .join("");

    directivesList.innerHTML = meta.instructions.map((s) => `<li>${s}</li>`).join("");
    impactBox.innerHTML = `💡 <strong>Impact Fact:</strong> ${meta.impact}`;

    stats.total += 1;
    if (meta.recyclable) stats.recyclable += 1;
    if (meta.compostable) stats.compost += 1;
    saveStats();

    const now = new Date();
    scanHistory.unshift({
      title: meta.title,
      bin: meta.bin,
      color: meta.color,
      confidence,
      time: now.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
    });
    scanHistory = scanHistory.slice(0, 6);
    saveHistory();
  }

  async function classifyFile(file) {
    analyzeBtn.disabled = true;
    analyzeBtn.textContent = "Classifying…";
    try {
      const formData = new FormData();
      formData.append("image", file);
      const res = await fetch("/api/predict", { method: "POST", body: formData });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Prediction failed");
      renderPrediction(data);
    } catch (err) {
      resultBadge.textContent = "Error";
      alert(err.message);
    } finally {
      analyzeBtn.disabled = !selectedFile;
      analyzeBtn.textContent = "Classify Image";
    }
  }

  async function startCamera() {
    if (cameraStream) return;
    try {
      cameraStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" } });
      cameraVideo.srcObject = cameraStream;
    } catch (err) {
      alert("Could not access camera: " + err.message);
    }
  }

  function stopCamera() {
    if (cameraStream) {
      cameraStream.getTracks().forEach((t) => t.stop());
      cameraStream = null;
      cameraVideo.srcObject = null;
    }
  }

  async function captureAndClassify() {
    if (!cameraStream) {
      await startCamera();
      return;
    }
    cameraCanvas.width = cameraVideo.videoWidth || 640;
    cameraCanvas.height = cameraVideo.videoHeight || 480;
    cameraCanvas.getContext("2d").drawImage(cameraVideo, 0, 0);
    const dataUrl = cameraCanvas.toDataURL("image/jpeg", 0.9);
    captureBtn.textContent = "Classifying…";
    try {
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image_base64: dataUrl }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Prediction failed");
      renderPrediction(data);
    } catch (err) {
      alert(err.message);
    } finally {
      captureBtn.textContent = "Capture & Classify";
    }
  }

  // Event Listeners
  modeUploadBtn.addEventListener("click", () => {
    modeUploadBtn.classList.add("active");
    modeCameraBtn.classList.remove("active");
    uploadPane.classList.remove("hidden");
    cameraPane.classList.add("hidden");
    stopCamera();
  });

  modeCameraBtn.addEventListener("click", () => {
    modeCameraBtn.classList.add("active");
    modeUploadBtn.classList.remove("active");
    cameraPane.classList.remove("hidden");
    uploadPane.classList.add("hidden");
    startCamera();
  });

  fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) showPreview(e.target.files[0]);
  });

  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("dragover");
  });

  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) showPreview(e.dataTransfer.files[0]);
  });

  analyzeBtn.addEventListener("click", () => {
    if (selectedFile) classifyFile(selectedFile);
  });

  clearBtn.addEventListener("click", clearPreview);
  captureBtn.addEventListener("click", captureAndClassify);
  stopCamBtn.addEventListener("click", stopCamera);

  resetStatsBtn.addEventListener("click", () => {
    stats = { total: 0, recyclable: 0, compost: 0 };
    scanHistory = [];
    saveStats();
    saveHistory();
  });

  // View Tab Navigation
  tabScannerBtn.addEventListener("click", () => {
    tabScannerBtn.classList.add("active");
    tabScannerBtn.setAttribute("aria-selected", "true");
    tabAnalyticsBtn.classList.remove("active");
    tabAnalyticsBtn.setAttribute("aria-selected", "false");
    viewScanner.classList.remove("hidden");
    viewAnalytics.classList.add("hidden");
  });

  tabAnalyticsBtn.addEventListener("click", () => {
    tabAnalyticsBtn.classList.add("active");
    tabAnalyticsBtn.setAttribute("aria-selected", "true");
    tabScannerBtn.classList.remove("active");
    tabScannerBtn.setAttribute("aria-selected", "false");
    viewAnalytics.classList.remove("hidden");
    viewScanner.classList.add("hidden");
  });

  // Initialize
  renderStats();
  renderHistory();
  loadBackendStats();

  // Offline GSAP 3.15.1 entrance choreography (respects prefers-reduced-motion)
  if (window.gsap) {
    const mm = gsap.matchMedia();
    mm.add("(prefers-reduced-motion: no-preference)", () => {
      const ctx = gsap.context(() => {
        gsap.from(".gsap-reveal", {
          y: 18,
          opacity: 0,
          duration: 0.55,
          stagger: 0.06,
          ease: "power3.out",
          clearProps: "transform,opacity",
        });
      });
      return () => ctx.revert();
    });
  }
})();
