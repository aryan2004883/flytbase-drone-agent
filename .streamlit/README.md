# 🚁 Drone Security Analyst Agent

A 2-tier Vision-Language security analyst prototype built for the **FlytBase Agentic AI Engineer Assignment**. It ingests drone patrol footage, filters out static frames locally using OpenCV, analyzes active frames with **Gemini 3.5 Flash Lite**, enforces deterministic after-hours safety guardrails, and indexes all events in SQLite.

🔗 **Live Deployed App:** [Launch Drone Mission Control](https://flytbase-drone-agent-wwotpzt3y9m4b64u4ji3bb.streamlit.app)

---

## 🏗️ Architecture (2-Tier Hybrid Pipeline)
1. **Tier 1 — Edge Motion Filter (OpenCV):** Converts sampled frames to grayscale, applies Gaussian blur, and runs `cv2.absdiff` frame differencing. Static frames below the sensitivity threshold are skipped to save VLM API cost and latency.
2. **Tier 2 — Multimodal VLM Analyst (Gemini):** Sends active frames + simulated telemetry (timestamp, zone, altitude, battery) + 3-event rolling memory to `gemini-3.5-flash-lite` (`google-genai` SDK) with strict JSON output.
3. **Deterministic Safety Guardrail:** A post-processing rule engine guarantees that any `person` detected between `22:00` and `05:00` is always escalated to `HIGH` (never downgraded by the LLM).
4. **Persistent Index & Q&A (SQLite):** Stores all structured logs in `drone_logs.db` for instant filtering, CSV export, and grounded Agent Q&A chat.

## ✨ Key Features
- **Live Feed & AI Summary:** Real-time frame analysis with color-coded telemetry cards (`NORMAL`, `WARNING`, `HIGH`).
- **Inject Emergency Scenario:** One-click simulation of a `00:01` Main Gate intruder to verify the deterministic after-hours rule.
- **Frame Index & Search:** Filter logs by Zone, Alert Level, or Keyword and export results to CSV.
- **Grounded Agent Q&A Chat:** Ask questions about the patrol grounded strictly in SQLite rows.
- **Automated Test Suite (4/4 Passing):** Offline verification of JSON logging, midnight intruder rule, SQLite querying, and motion-filter skip logic.

## 🚀 Run Locally
```bash
git clone [https://github.com/aryan2004883/flytbase-drone-agent.git](https://github.com/aryan2004883/flytbase-drone-agent.git)
cd flytbase-drone-agent
pip install -r requirements.txt
export GEMINI_API_KEY="your_api_key_here"
streamlit run app.py
