const form = document.getElementById("predict-form");
const fileInput = document.getElementById("video");
const submitBtn = document.getElementById("submit-btn");
const statusBox = document.getElementById("status");
const resultBox = document.getElementById("result");

const labelEl = document.getElementById("result-label");
const probEl = document.getElementById("result-prob");
const confidenceEl = document.getElementById("result-confidence");
const totalFramesEl = document.getElementById("result-total-frames");
const fpsEl = document.getElementById("result-fps");
const segmentsEmptyEl = document.getElementById("segments-empty");
const segmentsListEl = document.getElementById("segments-list");
const timelineEl = document.getElementById("temporal-timeline");

function setLoading(isLoading) {
  submitBtn.disabled = isLoading;
  submitBtn.textContent = isLoading ? "Processing..." : "Analyze Now";
}

function resetResult() {
  resultBox.classList.add("hidden");
  resultBox.classList.remove("real", "fake");
  labelEl.classList.remove("real", "fake");
  segmentsListEl.innerHTML = "";
  timelineEl.innerHTML = "";
  segmentsEmptyEl.textContent = "No data yet.";
}

function formatTime(seconds) {
  const totalSeconds = Number(seconds) || 0;
  const mins = Math.floor(totalSeconds / 60);
  const secs = (totalSeconds % 60).toFixed(1).padStart(4, "0");
  return `${mins}:${secs}`;
}

function renderSegments(segments) {
  segmentsListEl.innerHTML = "";
  if (!segments || segments.length === 0) {
    segmentsEmptyEl.textContent = "No segment passed the threshold; showing the highest-scoring segment instead.";
    return;
  }

  segmentsEmptyEl.textContent = "";
  segments.forEach((segment) => {
    const item = document.createElement("li");
    item.className = "segment-item";
    item.innerHTML = `
      <div class="segment-left">
        <p class="segment-rank">Top ${segment.rank}</p>
        <p>${formatTime(segment.start_sec)} - ${formatTime(segment.end_sec)}</p>
      </div>
      <div class="segment-right">
        <p>${(segment.fake_probability * 100).toFixed(2)}%</p>
      </div>
    `;
    segmentsListEl.appendChild(item);
  });
}

function renderTimeline(temporalScores) {
  timelineEl.innerHTML = "";
  if (!temporalScores || temporalScores.length === 0) {
    timelineEl.innerHTML = '<p class="muted">No temporal data available.</p>';
    return;
  }

  temporalScores.forEach((score) => {
    const row = document.createElement("div");
    row.className = "timeline-row";
    const percent = Math.max(0, Math.min(100, score.fake_probability * 100));

    row.innerHTML = `
      <span class="timeline-time">${formatTime(score.start_sec)} - ${formatTime(score.end_sec)}</span>
      <div class="timeline-bar"><div class="timeline-fill" style="width:${percent}%"></div></div>
      <span class="timeline-score">${percent.toFixed(1)}%</span>
    `;
    timelineEl.appendChild(row);
  });
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  statusBox.textContent = "";
  resetResult();

  const file = fileInput.files[0];
  if (!file) {
    statusBox.textContent = "Please select a video file.";
    return;
  }

  const data = new FormData();
  data.append("file", file);

  try {
    setLoading(true);
    statusBox.textContent = "Uploading and analyzing...";

    const response = await fetch("/predict", {
      method: "POST",
      body: data,
    });

    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.detail || "Prediction failed.");
    }

    labelEl.textContent = payload.label;
    labelEl.classList.add(payload.label === "FAKE" ? "fake" : "real");
    probEl.textContent = `${(payload.fake_probability * 100).toFixed(2)}%`;
    confidenceEl.textContent = `${(payload.confidence * 100).toFixed(2)}%`;
    totalFramesEl.textContent = String(payload.video_meta?.total_frames ?? "-");
    fpsEl.textContent = String(payload.video_meta?.fps ?? "-");

    renderSegments(payload.suspicious_segments);
    renderTimeline(payload.temporal_scores);

    resultBox.classList.remove("hidden");
    resultBox.classList.add(payload.label === "FAKE" ? "fake" : "real");
    statusBox.textContent = "Analysis complete.";
  } catch (error) {
    statusBox.textContent = error.message || "Unknown error.";
  } finally {
    setLoading(false);
  }
});
