/**
 * Shared dashboard UI utilities: mobile navigation, safe HTML escaping,
 * toast alerts, and live recognition threshold configuration.
 */

function escapeHtml(value) {
  if (value === null || value === undefined) return "";
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function showAlert(containerId, message, type = "info") {
  const el = document.getElementById(containerId);
  if (!el) return;
  el.className = `alert alert-${type}`;
  el.textContent = message;
  el.classList.remove("hidden");
}

function hideAlert(containerId) {
  const el = document.getElementById(containerId);
  if (!el) return;
  el.classList.add("hidden");
}

document.addEventListener("DOMContentLoaded", () => {
  const sidebar = document.getElementById("sidebar");
  const toggleBtn = document.getElementById("menu-toggle");
  if (sidebar && toggleBtn) {
    toggleBtn.addEventListener("click", () => {
      sidebar.classList.toggle("open");
    });
  }

  // Dashboard threshold slider handler
  const thresholdSlider = document.getElementById("threshold-slider");
  const thresholdValue = document.getElementById("threshold-value");
  const thresholdSaveBtn = document.getElementById("save-threshold-btn");

  if (thresholdSlider && thresholdValue) {
    thresholdSlider.addEventListener("input", () => {
      thresholdValue.textContent = Number(thresholdSlider.value).toFixed(2);
    });
  }

  if (thresholdSaveBtn && thresholdSlider) {
    thresholdSaveBtn.addEventListener("click", async () => {
      thresholdSaveBtn.disabled = true;
      try {
        const res = await fetch("/api/settings/threshold", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ threshold: Number(thresholdSlider.value) }),
        });
        const data = await res.json();
        if (!res.ok) {
          showAlert("dashboard-alert", data.error || "Failed to update threshold.", "danger");
        } else {
          showAlert(
            "dashboard-alert",
            `Recognition threshold updated to ${Number(data.threshold).toFixed(2)}.`,
            "success"
          );
          const badge = document.getElementById("topbar-threshold");
          if (badge) badge.textContent = `Threshold: ${Number(data.threshold).toFixed(2)}`;
        }
      } catch (err) {
        showAlert("dashboard-alert", "Network error while updating threshold.", "danger");
      } finally {
        thresholdSaveBtn.disabled = false;
      }
    });
  }
});
