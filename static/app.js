const form = document.querySelector("#uploadForm");
const fileInput = document.querySelector("#audioFile");
const fileName = document.querySelector("#fileName");
const notice = document.querySelector("#notice");
const taskMeta = document.querySelector("#taskMeta");
const submitButton = document.querySelector("#submitButton");
const statusText = document.querySelector("#statusText");
const modelBadge = document.querySelector("#modelBadge");
const exportButton = document.querySelector("#exportButton");
const emptyState = document.querySelector("#emptyState");
const views = {
  minutes: document.querySelector("#minutesView"),
  transcript: document.querySelector("#transcriptView"),
  speakers: document.querySelector("#speakersView"),
};

let currentRecord = null;
let pollTimer = null;

loadStatus();

fileInput.addEventListener("change", () => {
  const file = fileInput.files[0];
  fileName.textContent = file ? file.name : "WAV、MP3、FLAC 优先";
});

document.querySelectorAll(".tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((item) => item.classList.remove("active"));
    Object.values(views).forEach((view) => view.classList.remove("active"));
    tab.classList.add("active");
    views[tab.dataset.tab].classList.add("active");
  });
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!fileInput.files[0]) return;

  const data = new FormData();
  data.append("file", fileInput.files[0]);
  data.append("language", document.querySelector("#language").value);
  data.append("max_speakers", document.querySelector("#maxSpeakers").value);

  setBusy(true);
  setNotice("已提交转写任务，正在排队。");
  taskMeta.textContent = "";
  try {
    const response = await fetch("/api/transcribe", {
      method: "POST",
      body: data,
    });
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.detail || "转写失败");
    }
    pollTask(payload.id);
  } catch (error) {
    setNotice(error.message, true);
    setBusy(false);
    taskMeta.textContent = "";
  }
});

async function pollTask(taskId) {
  clearTimeout(pollTimer);
  try {
    const response = await fetch(`/api/tasks/${taskId}`);
    const task = await response.json();
    if (!response.ok) {
      throw new Error(task.detail || "读取任务状态失败");
    }
    renderTask(task);
    if (task.status === "done") {
      const record = task.result || (task.record_id ? await loadRecord(task.record_id) : null);
      if (!record || !record.minutes) {
        throw new Error("任务已完成，但结果记录不完整。请刷新页面后重试。");
      }
      currentRecord = record;
      renderRecord(record);
      setNotice(`已生成记录 ${task.record_id}`);
      setBusy(false);
      return;
    }
    if (task.status === "failed") {
      throw new Error(task.error || "转写失败");
    }
    pollTimer = setTimeout(() => pollTask(taskId), 2500);
  } catch (error) {
    setNotice(error.message, true);
    setBusy(false);
  }
}

async function loadRecord(recordId) {
  const response = await fetch(`/api/records/${recordId}`);
  const record = await response.json();
  if (!response.ok) {
    throw new Error(record.detail || "读取转写记录失败");
  }
  return record;
}

function renderTask(task) {
  const started = task.started_at ? formatDateTime(task.started_at) : "未开始";
  const finished = task.finished_at ? formatDateTime(task.finished_at) : "未结束";
  const elapsed = task.elapsed_seconds == null ? runningElapsed(task) : `${Number(task.elapsed_seconds).toFixed(1)} 秒`;
  const label = {
    queued: "排队中",
    running: "转写中",
    done: "已完成",
    failed: "失败",
  }[task.status] || task.status;
  setNotice(`${label}：${task.filename}`);
  taskMeta.textContent = `任务 ${task.id} · 开始 ${started} · 结束 ${finished} · 耗时 ${elapsed}`;
}

function runningElapsed(task) {
  if (!task.started_at) return "-";
  const seconds = Math.max(0, (Date.now() - new Date(task.started_at).getTime()) / 1000);
  return `${seconds.toFixed(1)} 秒`;
}

function formatDateTime(value) {
  return new Date(value).toLocaleString("zh-CN", { hour12: false });
}

exportButton.addEventListener("click", async () => {
  if (!currentRecord) return;
  const response = await fetch(`/api/records/${currentRecord.id}/markdown`);
  const text = await response.text();
  const blob = new Blob([text], { type: "text/markdown;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `${currentRecord.minutes.title || "minutes"}.md`;
  link.click();
  URL.revokeObjectURL(url);
});

async function loadStatus() {
  try {
    const response = await fetch("/api/status");
    const status = await response.json();
    modelBadge.textContent = status.asr_engine;
    if (status.asr_configured) {
      statusText.textContent = `模型：${status.asr_model_path}`;
    } else {
      statusText.textContent = "未配置 ASR_MODEL_PATH，上传前请绑定本地模型。";
      notice.textContent = "设置 ASR_MODEL_PATH 后重启服务即可启用转写。";
    }
  } catch {
    statusText.textContent = "无法读取服务状态。";
  }
}

function renderRecord(record) {
  if (!record || !record.minutes) {
    setNotice("结果记录不完整，无法渲染。", true);
    return;
  }
  emptyState.classList.add("hidden");
  exportButton.disabled = false;
  renderMinutes(record.minutes);
  renderTranscript(record.segments || []);
  renderSpeakers(record.minutes.speaker_stats || []);
}

function renderMinutes(minutes) {
  minutes = minutes || {};
  views.minutes.innerHTML = `
    <section class="section">
      <h2>${escapeHtml(minutes.title || "录音纪要")}</h2>
      <p class="summary">${escapeHtml(minutes.summary || "暂无摘要。")}</p>
    </section>
    ${renderListSection("要点", minutes.key_points || [])}
    ${renderListSection("决策", minutes.decisions || [])}
    ${renderActionItems(minutes.action_items || [])}
    ${renderListSection("问题", minutes.open_questions || [])}
  `;
}

function renderTranscript(segments) {
  views.transcript.innerHTML = `
    <section class="section">
      <h2>原文记录</h2>
      <div class="list">
        ${segments
          .map(
            (segment) => `
              <div class="segment">
                <span class="time">${formatTime(segment.start)} - ${formatTime(segment.end)}</span>
                <span class="speaker">${escapeHtml(segment.speaker)}</span>
                <span>${escapeHtml(segment.text)}</span>
              </div>
            `,
          )
          .join("")}
      </div>
    </section>
  `;
}

function renderSpeakers(stats) {
  views.speakers.innerHTML = `
    <section class="section">
      <h2>发言统计</h2>
      <div class="list">
        ${stats
          .map(
            (item) => `
              <div class="speaker-row">
                <strong>${escapeHtml(item.speaker)}</strong>
                <span>${Number(item.seconds).toFixed(1)} 秒</span>
                <span>${item.segments} 段</span>
                <span>${item.chars} 字</span>
              </div>
            `,
          )
          .join("")}
      </div>
    </section>
  `;
}

function renderListSection(title, items) {
  return `
    <section class="section">
      <h2>${title}</h2>
      <ul class="list">${(items && items.length ? items : ["无"]).map((item) => `<li>${escapeHtml(item)}</li>`).join("")}</ul>
    </section>
  `;
}

function renderActionItems(items) {
  const rows = items && items.length ? items : [{ text: "无" }];
  return `
    <section class="section">
      <h2>待办</h2>
      <ul class="list">
        ${rows
          .map((item) => {
            const meta = [item.owner ? `负责人：${item.owner}` : "", item.due ? `时间：${item.due}` : ""]
              .filter(Boolean)
              .join(" · ");
            return `<li>${escapeHtml(item.text)}${meta ? `<br><span class="time">${escapeHtml(meta)}</span>` : ""}</li>`;
          })
          .join("")}
      </ul>
    </section>
  `;
}

function setBusy(value) {
  submitButton.disabled = value;
  submitButton.textContent = value ? "转写中..." : "开始转写";
}

function setNotice(message, isError = false) {
  notice.textContent = message;
  notice.classList.toggle("error", isError);
}

function formatTime(seconds) {
  const value = Math.max(0, Math.floor(Number(seconds) || 0));
  const min = String(Math.floor(value / 60)).padStart(2, "0");
  const sec = String(value % 60).padStart(2, "0");
  return `${min}:${sec}`;
}

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}
