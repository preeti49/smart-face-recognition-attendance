/**
 * Webcam preview, canvas bounding-box overlay, live attendance scanning,
 * and multi-sample user biometric registration controller.
 */

async function startBrowserCamera(videoEl, placeholderEl) {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    throw new Error(
      "Browser webcam API is unavailable. Use localhost or enable camera permissions."
    );
  }
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
    audio: false,
  });
  videoEl.srcObject = stream;
  await videoEl.play();
  if (placeholderEl) placeholderEl.classList.add("hidden");
  return stream;
}

function stopBrowserCamera(videoEl, stream, placeholderEl) {
  if (stream) {
    stream.getTracks().forEach((track) => track.stop());
  }
  if (videoEl) {
    videoEl.srcObject = null;
  }
  if (placeholderEl) {
    placeholderEl.classList.remove("hidden");
  }
}

function captureVideoFrameAsBase64(videoEl) {
  const w = videoEl.videoWidth || 640;
  const h = videoEl.videoHeight || 480;
  const tempCanvas = document.createElement("canvas");
  tempCanvas.width = w;
  tempCanvas.height = h;
  const ctx = tempCanvas.getContext("2d");
  ctx.drawImage(videoEl, 0, 0, w, h);
  return tempCanvas.toDataURL("image/jpeg", 0.88);
}

function drawDetectionsOnOverlay(overlayCanvas, videoEl, detections, lowLightActive) {
  const w = videoEl.videoWidth || 640;
  const h = videoEl.videoHeight || 480;
  if (overlayCanvas.width !== w || overlayCanvas.height !== h) {
    overlayCanvas.width = w;
    overlayCanvas.height = h;
  }
  const ctx = overlayCanvas.getContext("2d");
  ctx.clearRect(0, 0, w, h);

  if (lowLightActive) {
    ctx.fillStyle = "rgba(15, 23, 42, 0.75)";
    ctx.fillRect(10, h - 34, 180, 24);
    ctx.fillStyle = "#fbbf24";
    ctx.font = "12px sans-serif";
    ctx.fillText("Low-light CLAHE active", 18, h - 18);
  }

  if (!detections || detections.length === 0) {
    ctx.fillStyle = "rgba(15, 23, 42, 0.78)";
    ctx.fillRect(12, 12, 175, 32);
    ctx.fillStyle = "#cbd5e1";
    ctx.font = "600 14px sans-serif";
    ctx.fillText("No face detected", 22, 33);
    return;
  }

  detections.forEach((item) => {
    const [x1, y1, x2, y2] = item.bbox;
    const color = item.matched ? "#16a34a" : "#dc2626";
    const text = `${item.label} (${Number(item.similarity).toFixed(2)})`;

    ctx.strokeStyle = color;
    ctx.lineWidth = 3;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

    ctx.font = "600 13px sans-serif";
    const textWidth = ctx.measureText(text).width;
    const pillY = Math.max(0, y1 - 24);
    ctx.fillStyle = color;
    ctx.fillRect(x1, pillY, textWidth + 14, 24);
    ctx.fillStyle = "#ffffff";
    ctx.fillText(text, x1 + 7, pillY + 16);
  });
}

// =========================================================================
// Live Scanner Page (index.html)
// =========================================================================
function initLiveScannerPage() {
  const videoEl = document.getElementById("scanner-video");
  const overlayEl = document.getElementById("scanner-overlay");
  const serverFeedEl = document.getElementById("server-feed-img");
  const placeholderEl = document.getElementById("scanner-placeholder");
  const startBtn = document.getElementById("start-scanner-btn");
  const stopBtn = document.getElementById("stop-scanner-btn");
  const scanOnceBtn = document.getElementById("scan-once-btn");
  const serverModeBtn = document.getElementById("server-feed-btn");
  const autoScanCheckbox = document.getElementById("auto-scan-toggle");
  const feedListEl = document.getElementById("recognition-feed");
  const latencyEl = document.getElementById("scan-latency");
  const faceCountEl = document.getElementById("scan-face-count");

  if (!videoEl || !startBtn) return;

  let mediaStream = null;
  let scanTimer = null;
  let isScanning = false;

  async function scanCurrentFrame() {
    if (!mediaStream || isScanning) return;
    isScanning = true;
    try {
      const imageB64 = captureVideoFrameAsBase64(videoEl);
      const res = await fetch("/api/recognize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image: imageB64, mark_attendance: true }),
      });
      const data = await res.json();
      if (!res.ok) {
        showAlert("scanner-alert", data.error || "Recognition request failed.", "danger");
        return;
      }
      hideAlert("scanner-alert");

      drawDetectionsOnOverlay(
        overlayEl,
        videoEl,
        data.detections,
        data.metadata && data.metadata.low_light_enhanced
      );

      if (latencyEl && data.metadata) {
        latencyEl.textContent = `${data.metadata.processing_time_ms} ms`;
      }
      if (faceCountEl && data.metadata) {
        faceCountEl.textContent = String(data.metadata.face_count);
      }

      if (feedListEl && data.detections.length > 0) {
        const rowsHtml = data.detections
          .map((d) => {
            let badgeClass = "badge-danger";
            let statusText = "UNKNOWN";
            if (d.attendance_status === "recorded") {
              badgeClass = "badge-success";
              statusText = `Marked @ ${escapeHtml(d.check_in_time)}`;
            } else if (d.attendance_status === "duplicate") {
              badgeClass = "badge-info";
              statusText = "Already Marked Today";
            }
            return `
              <div class="feed-item">
                <div>
                  <strong>${escapeHtml(d.label)}</strong><br/>
                  <span class="card-subtitle">Similarity: ${Number(d.similarity).toFixed(3)}</span>
                </div>
                <span class="badge ${badgeClass}">${statusText}</span>
              </div>`;
          })
          .join("");
        feedListEl.innerHTML = rowsHtml;
      } else if (feedListEl) {
        feedListEl.innerHTML =
          '<div class="feed-item"><span class="card-subtitle">No face detected in current frame.</span></div>';
      }
    } catch (err) {
      showAlert("scanner-alert", "Unable to reach recognition API.", "danger");
    } finally {
      isScanning = false;
    }
  }

  function startAutoLoop() {
    stopAutoLoop();
    if (autoScanCheckbox && autoScanCheckbox.checked && mediaStream) {
      scanTimer = setInterval(scanCurrentFrame, 1200);
    }
  }

  function stopAutoLoop() {
    if (scanTimer) {
      clearInterval(scanTimer);
      scanTimer = null;
    }
  }

  startBtn.addEventListener("click", async () => {
    try {
      if (serverFeedEl) {
        serverFeedEl.src = "";
        serverFeedEl.classList.add("hidden");
      }
      videoEl.classList.remove("hidden");
      overlayEl.classList.remove("hidden");
      mediaStream = await startBrowserCamera(videoEl, placeholderEl);
      startBtn.disabled = true;
      stopBtn.disabled = false;
      scanOnceBtn.disabled = false;
      hideAlert("scanner-alert");
      startAutoLoop();
    } catch (err) {
      showAlert("scanner-alert", err.message, "danger");
    }
  });

  stopBtn.addEventListener("click", () => {
    stopAutoLoop();
    stopBrowserCamera(videoEl, mediaStream, placeholderEl);
    mediaStream = null;
    if (serverFeedEl) {
      serverFeedEl.src = "";
      serverFeedEl.classList.add("hidden");
    }
    const ctx = overlayEl.getContext("2d");
    ctx.clearRect(0, 0, overlayEl.width, overlayEl.height);
    startBtn.disabled = false;
    stopBtn.disabled = true;
    scanOnceBtn.disabled = true;
  });

  scanOnceBtn.addEventListener("click", scanCurrentFrame);

  if (autoScanCheckbox) {
    autoScanCheckbox.addEventListener("change", () => {
      if (autoScanCheckbox.checked) startAutoLoop();
      else stopAutoLoop();
    });
  }

  if (serverModeBtn && serverFeedEl) {
    serverModeBtn.addEventListener("click", () => {
      stopAutoLoop();
      stopBrowserCamera(videoEl, mediaStream, placeholderEl);
      mediaStream = null;
      videoEl.classList.add("hidden");
      overlayEl.classList.add("hidden");
      placeholderEl.classList.add("hidden");
      serverFeedEl.src = `/video_feed?t=${Date.now()}`;
      serverFeedEl.classList.remove("hidden");
      startBtn.disabled = false;
      stopBtn.disabled = false;
      scanOnceBtn.disabled = true;
    });
  }
}

// =========================================================================
// User Registration Page (register.html)
// =========================================================================
function initRegisterPage() {
  const videoEl = document.getElementById("reg-video");
  const placeholderEl = document.getElementById("reg-placeholder");
  const startBtn = document.getElementById("reg-start-cam");
  const stopBtn = document.getElementById("reg-stop-cam");
  const formEl = document.getElementById("register-form");
  const submitBtn = document.getElementById("reg-submit-btn");
  const progressTrack = document.getElementById("reg-progress-track");
  const progressFill = document.getElementById("reg-progress-fill");
  const progressText = document.getElementById("reg-progress-text");
  const usersBody = document.getElementById("users-table-body");

  if (!videoEl || !formEl) return;

  let mediaStream = null;

  startBtn.addEventListener("click", async () => {
    try {
      mediaStream = await startBrowserCamera(videoEl, placeholderEl);
      startBtn.disabled = true;
      stopBtn.disabled = false;
      submitBtn.disabled = false;
      hideAlert("register-alert");
    } catch (err) {
      showAlert("register-alert", err.message, "danger");
    }
  });

  stopBtn.addEventListener("click", () => {
    stopBrowserCamera(videoEl, mediaStream, placeholderEl);
    mediaStream = null;
    startBtn.disabled = false;
    stopBtn.disabled = true;
    submitBtn.disabled = true;
  });

  async function refreshUsersTable() {
    if (!usersBody) return;
    const res = await fetch("/api/users");
    if (!res.ok) return;
    const data = await res.json();
    if (!data.users || data.users.length === 0) {
      usersBody.innerHTML =
        '<tr><td colspan="6" class="card-subtitle">No registered users yet.</td></tr>';
      return;
    }
    usersBody.innerHTML = data.users
      .map(
        (u) => `
        <tr>
          <td><strong>${escapeHtml(u.user_code)}</strong></td>
          <td>${escapeHtml(u.full_name)}</td>
          <td>${escapeHtml(u.department || "-")}</td>
          <td>${escapeHtml(u.sample_count)}</td>
          <td><span class="badge badge-info">${escapeHtml(u.model_name || "arcface")}</span></td>
          <td>
            <button type="button" class="btn btn-danger btn-sm delete-user-btn" data-code="${escapeHtml(u.user_code)}">
              Delete
            </button>
          </td>
        </tr>`
      )
      .join("");
  }

  if (usersBody) {
    usersBody.addEventListener("click", async (event) => {
      const btn = event.target.closest(".delete-user-btn");
      if (!btn) return;
      const code = btn.getAttribute("data-code");
      if (!confirm(`Delete user ${code} and permanently erase their biometric embedding?`)) {
        return;
      }
      btn.disabled = true;
      try {
        const res = await fetch(`/api/users/${encodeURIComponent(code)}`, {
          method: "DELETE",
        });
        const data = await res.json();
        if (!res.ok) {
          showAlert("register-alert", data.error || "Delete failed.", "danger");
        } else {
          showAlert("register-alert", `Deleted user ${code} and biometric record.`, "success");
          await refreshUsersTable();
        }
      } catch (err) {
        showAlert("register-alert", "Network error deleting user.", "danger");
      } finally {
        btn.disabled = false;
      }
    });
  }

  formEl.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!mediaStream) {
      showAlert("register-alert", "Start the webcam before capturing samples.", "danger");
      return;
    }
    const consentEl = document.getElementById("reg-consent");
    if (!consentEl.checked) {
      showAlert("register-alert", "Participant consent is required.", "danger");
      return;
    }

    const requiredSamples = Number(formEl.getAttribute("data-samples") || "5");
    submitBtn.disabled = true;
    progressTrack.classList.remove("hidden");
    const frames = [];

    try {
      for (let i = 1; i <= requiredSamples; i++) {
        progressText.textContent = `Capturing face sample ${i} of ${requiredSamples}...`;
        progressFill.style.width = `${Math.round((i / requiredSamples) * 100)}%`;
        frames.push(captureVideoFrameAsBase64(videoEl));
        if (i < requiredSamples) {
          await new Promise((r) => setTimeout(r, 320));
        }
      }

      progressText.textContent = "Validating faces & generating ArcFace embedding...";
      const payload = {
        user_code: document.getElementById("reg-user-code").value,
        full_name: document.getElementById("reg-full-name").value,
        department: document.getElementById("reg-department").value,
        email: document.getElementById("reg-email").value,
        consent_given: consentEl.checked,
        frames,
      };

      const res = await fetch("/api/users/register", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();

      if (!res.ok) {
        showAlert("register-alert", data.error || "Registration failed.", "danger");
      } else {
        showAlert(
          "register-alert",
          `Registered ${data.user.full_name} (${data.user.user_code}) with ${data.user.sample_count} samples.`,
          "success"
        );
        formEl.reset();
        await refreshUsersTable();
      }
    } catch (err) {
      showAlert("register-alert", "Failed to submit registration.", "danger");
    } finally {
      submitBtn.disabled = false;
      progressTrack.classList.add("hidden");
      progressFill.style.width = "0%";
      progressText.textContent = "";
    }
  });
}

document.addEventListener("DOMContentLoaded", () => {
  initLiveScannerPage();
  initRegisterPage();
});
