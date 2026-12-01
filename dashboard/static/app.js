const JOINT_NAMES = [
  "shoulder_pan",
  "shoulder_lift",
  "elbow_flex",
  "wrist_flex",
  "wrist_roll",
  "gripper",
];

function initJointBars() {
  const grid = document.getElementById("joints-grid");
  grid.innerHTML = JOINT_NAMES.map(
    (name, idx) => `
      <div class="joint-row">
        <div class="joint-hdr">
          <span>${name}</span>
          <strong id="jval-${idx}">0.00</strong>
        </div>
        <div class="bar-track">
          <div class="bar-fill bar-cyan" id="jbar-${idx}" style="width: 50%"></div>
        </div>
      </div>`
  ).join("");
}

function appendLog(msg, level = "info") {
  const el = document.getElementById("console-log");
  const ts = new Date().toLocaleTimeString("en-GB", { hour12: false });
  const row = document.createElement("div");
  row.className = level === "err" ? "log-err" : level === "warn" ? "log-warn" : level === "ok" ? "log-ok" : "";
  row.textContent = `[${ts}] ${msg}`;
  el.appendChild(row);
  el.scrollTop = el.scrollHeight;
}

async function pollStatus() {
  try {
    const res = await fetch("/api/status");
    if (!res.ok) return;
    const data = await res.json();

    // ZMQ & Sync Telemetry
    const skew = Number(data.skew_ms ?? 0);
    const dropPct = Number(data.drop_rate ?? 0) * 100;
    const fps = Number(data.fps ?? 0);
    const zmqOnline = Boolean(data.zmq_online ?? true);

    const zmqEl = document.getElementById("m-zmq");
    zmqEl.textContent = zmqOnline ? "ONLINE" : "OFFLINE";
    zmqEl.style.color = zmqOnline ? "var(--ok)" : "var(--danger)";

    const skewEl = document.getElementById("m-skew");
    skewEl.textContent = `${skew.toFixed(1)} ms`;
    skewEl.style.color = skew > 25 ? "var(--danger)" : skew > 15 ? "var(--amber)" : "var(--ok)";

    const dropEl = document.getElementById("m-drop");
    dropEl.textContent = `${dropPct.toFixed(1)}%`;
    dropEl.style.color = dropPct > 5 ? "var(--danger)" : "var(--ok)";

    document.getElementById("m-fps").textContent = `${fps.toFixed(0)} Hz`;

    // Hybrid Depth-Grasp Telemetry
    const depthM = data.wrist_depth_m;
    const alpha = Number(data.alpha ?? 0);
    const phase = String(data.phase ?? "policy_approach").toUpperCase();
    const retries = Number(data.grasp_retries ?? 0);

    document.getElementById("badge-depth").textContent =
      depthM != null ? `${(depthM * 100).toFixed(1)} cm` : "-- cm";
    document.getElementById("hud-depth-val").textContent =
      depthM != null ? `P20: ${(depthM * 100).toFixed(1)} cm` : "P20: BLIND / OOR";

    document.getElementById("badge-phase").textContent = phase;
    document.getElementById("val-alpha").textContent = `${alpha.toFixed(2)} (${
      alpha > 0.5 ? "DEPTH" : "POLICY"
    })`;
    document.getElementById("bar-alpha").style.width = `${Math.round(alpha * 100)}%`;
    document.getElementById("val-retries").textContent = String(retries);

    // 6-DOF Joint Positions (normalized [-pi/2, pi/2] -> [0, 100%])
    const qpos = data.qpos || [];
    for (let i = 0; i < JOINT_NAMES.length; i++) {
      const v = Number(qpos[i] ?? 0);
      const pct = Math.max(0, Math.min(100, ((v + 1.57) / 3.14) * 100));
      document.getElementById(`jval-${i}`).textContent = v.toFixed(2);
      document.getElementById(`jbar-${i}`).style.width = `${pct.toFixed(0)}%`;
    }
  } catch (_) {
    document.getElementById("m-zmq").textContent = "DISCONNECTED";
    document.getElementById("m-zmq").style.color = "var(--danger)";
  }
}

async function pollEvalSummary() {
  try {
    const res = await fetch("/api/eval/summary");
    if (!res.ok) return;
    const s = await res.json();
    const pct = Number(s.pc_success ?? 0);
    const nOk = Number(s.n_success ?? 0);
    const nTot = Number(s.n_trials ?? 0);

    document.getElementById("eval-overall-pct").textContent = `${pct.toFixed(1)}% (${nOk}/${nTot})`;
    document.getElementById("bar-overall").style.width = `${Math.min(100, pct)}%`;

    const perCond = s.per_condition || {};
    const entries = Object.entries(perCond);
    const list = document.getElementById("cond-list");
    if (!entries.length) return;

    list.innerHTML = entries
      .map(([cid, row]) => {
        const cPct = Number(row.pc_success ?? 0);
        return `
          <div class="cond-item">
            <div class="cond-hdr">
              <span>${cid}</span>
              <span>${cPct.toFixed(0)}% (${row.n_success}/${row.n})</span>
            </div>
            <div class="bar-track">
              <div class="bar-fill bar-ok" style="width: ${Math.min(100, cPct)}%"></div>
            </div>
          </div>`;
      })
      .join("");
  } catch (_) {}
}

async function postAction(url, body = {}) {
  try {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const out = await res.json().catch(() => ({}));
    appendLog(`${url} -> ${res.ok ? "OK" : "ERR"} ${out.message || ""}`, res.ok ? "ok" : "err");
  } catch (e) {
    appendLog(`${url} failed: ${e.message}`, "err");
  }
}

document.addEventListener("DOMContentLoaded", () => {
  initJointBars();
  appendLog("SO-101 RUI initialized. Polling telemetry...", "ok");

  document.getElementById("btn-start-eval").addEventListener("click", () => {
    postAction("/api/eval/start", {
      policy: document.getElementById("sel-policy").value,
      protocol: document.getElementById("sel-protocol").value,
      resume: document.getElementById("chk-resume").checked,
    });
  });
  document.getElementById("btn-stop-eval").addEventListener("click", () => postAction("/api/eval/stop"));
  document.getElementById("btn-home").addEventListener("click", () => postAction("/api/robot/home"));
  document.getElementById("btn-estop").addEventListener("click", () => {
    appendLog("E-STOP TRIGGERED", "err");
    postAction("/api/robot/estop");
  });
  document.getElementById("btn-clear-log").addEventListener("click", () => {
    document.getElementById("console-log").innerHTML = "";
  });

  setInterval(pollStatus, 250);
  setInterval(pollEvalSummary, 1000);
});
