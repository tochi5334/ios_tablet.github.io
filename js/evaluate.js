// ==============================
// 連続ジェスチャ評価スクリプト
// PC版 evaluate_continuous_latency.py と同等の機能
// ==============================

const video = document.getElementById("video");

// ==============================
// Wake Lock & NoSleep（画面スリープ・自動リロード防止）
// ==============================
let wakeLock = null;
let noSleep = null;

async function requestWakeLock() {
    // NoSleep.js（iOS Safari対応）
    try {
        if (typeof NoSleep !== 'undefined') {
            noSleep = new NoSleep();
            // 評価開始ボタンで有効化（ユーザー操作が必要）
            document.getElementById('startBtn').addEventListener('click', () => {
                noSleep.enable();
                console.log('NoSleep 有効化');
            }, { once: true });
        }
    } catch (err) {
        console.log('NoSleep 初期化失敗:', err);
    }

    // Wake Lock API（Chrome/Edge対応）
    try {
        if ('wakeLock' in navigator) {
            wakeLock = await navigator.wakeLock.request('screen');
            console.log('Wake Lock 有効化');
            wakeLock.addEventListener('release', () => {
                console.log('Wake Lock 解除');
            });
        }
    } catch (err) {
        console.log('Wake Lock 取得失敗:', err);
    }
}

// ページが再表示されたときに再取得
document.addEventListener('visibilitychange', async () => {
    if (document.visibilityState === 'visible' && wakeLock === null) {
        await requestWakeLock();
    }
});
const CLASS_NAMES = ["Fist", "Hand Open", "V Sign", "OK Sign", "Pointing Up", "Thumbs Up"];

// 評価対象のシーケンス（Thumbs Upは精度が低いため除外）
const TARGET_SEQUENCES = [
    { from: 0, to: 1, name: "Fist → Hand Open" },
    { from: 0, to: 2, name: "Fist → V Sign" }
];

const TRIALS_PER_GESTURE = 10;
const TIMEOUT_SECONDS = 5;
const STABILITY_THRESHOLD = 5;

// 状態管理
let evaluationActive = false;
let trialOrder = [];
let currentTrialIndex = 0;
let trialResults = [];
let phase = "idle";  // idle, ready_fist, waiting_target
let trialStartTime = null;
let fistStableTime = null;

// ジェスチャ認識用
let onnxSession = null;
let frameHistory = [];
let currentStableGesture = null;

// ==============================
// 状態保存・復元（リロード対策）
// ==============================
const STORAGE_KEY = 'gesture_eval_state';

function saveState() {
    const state = {
        evaluationActive,
        trialOrder,
        currentTrialIndex,
        trialResults,
        phase,
        savedAt: Date.now()
    };
    localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
    console.log('状態保存:', currentTrialIndex + 1, '/', trialOrder.length);
}

function loadState() {
    try {
        const saved = localStorage.getItem(STORAGE_KEY);
        if (!saved) return false;

        const state = JSON.parse(saved);
        // 10分以上経過していたら破棄
        if (Date.now() - state.savedAt > 10 * 60 * 1000) {
            localStorage.removeItem(STORAGE_KEY);
            return false;
        }

        evaluationActive = state.evaluationActive;
        trialOrder = state.trialOrder;
        currentTrialIndex = state.currentTrialIndex;
        trialResults = state.trialResults;
        phase = "idle";  // フェーズはリセット

        return evaluationActive;
    } catch (e) {
        console.log('状態復元失敗:', e);
        return false;
    }
}

function clearState() {
    localStorage.removeItem(STORAGE_KEY);
}

// リセット機能
function resetEvaluation() {
    if (!confirm('評価をリセットしますか？')) return;

    evaluationActive = false;
    trialOrder = [];
    currentTrialIndex = 0;
    trialResults = [];
    phase = "idle";
    clearState();
    resetStability();

    document.getElementById("startBtn").disabled = false;
    document.getElementById("nextBtn").disabled = true;
    document.getElementById("downloadBtn").disabled = true;
    document.getElementById("trialNum").textContent = "0";
    document.getElementById("target").textContent = "ターゲット: --";
    document.getElementById("phase").textContent = "リセットしました。「評価開始」を押してください。";
    document.getElementById("feedback").textContent = "";
    document.getElementById("result").style.display = "none";
}

// ==============================
// ONNX モデル読み込み
// ==============================
async function loadOnnxModel() {
    try {
        onnxSession = await ort.InferenceSession.create('/models/gesture_mlp.onnx');
        console.log("ONNXモデル読み込み完了");
        document.getElementById("phase").textContent = "モデル読み込み完了。「評価開始」を押してください。";
    } catch (e) {
        console.error("モデル読み込みエラー:", e);
        document.getElementById("phase").textContent = "エラー: モデル読み込み失敗";
    }
}

// ==============================
// ジェスチャ推論
// ==============================
async function predictGesture(landmarks) {
    if (!onnxSession) return null;

    const inputData = new Float32Array(63);
    for (let i = 0; i < 21; i++) {
        inputData[i * 3] = landmarks[i].x;
        inputData[i * 3 + 1] = landmarks[i].y;
        inputData[i * 3 + 2] = landmarks[i].z;
    }

    const inputTensor = new ort.Tensor('float32', inputData, [1, 63]);
    const results = await onnxSession.run({ input: inputTensor });
    const output = results.output.data;

    let maxIdx = 0;
    for (let i = 1; i < output.length; i++) {
        if (output[i] > output[maxIdx]) maxIdx = i;
    }
    return maxIdx;
}

// ==============================
// 安定ジェスチャ判定
// ==============================
function updateStability(prediction) {
    frameHistory.push(prediction);
    if (frameHistory.length > 10) {
        frameHistory.shift();
    }

    if (frameHistory.length < STABILITY_THRESHOLD) {
        return { prediction, stableGesture: null, isNewStable: false };
    }

    const recentFrames = frameHistory.slice(-STABILITY_THRESHOLD);
    const isStable = recentFrames.every(g => g === recentFrames[0]);

    let isNewStable = false;

    if (isStable) {
        const dominantGesture = recentFrames[0];
        if (currentStableGesture !== dominantGesture) {
            currentStableGesture = dominantGesture;
            isNewStable = true;
        }
    }

    return { prediction, stableGesture: currentStableGesture, isNewStable };
}

function resetStability() {
    frameHistory = [];
    currentStableGesture = null;
}

// ==============================
// 評価開始
// ==============================
function startEvaluation() {
    // 試行順序を生成（ランダム化）
    trialOrder = [];
    for (let seq of TARGET_SEQUENCES) {
        for (let i = 0; i < TRIALS_PER_GESTURE; i++) {
            trialOrder.push({ ...seq });
        }
    }
    // シャッフル
    for (let i = trialOrder.length - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        [trialOrder[i], trialOrder[j]] = [trialOrder[j], trialOrder[i]];
    }

    currentTrialIndex = 0;
    trialResults = [];
    evaluationActive = true;

    document.getElementById("totalTrials").textContent = trialOrder.length;
    document.getElementById("startBtn").disabled = true;
    document.getElementById("nextBtn").disabled = false;
    document.getElementById("result").style.display = "none";

    updateTrialDisplay();
    document.getElementById("phase").textContent = "「次の試行」を押して開始";
}

// ==============================
// 次の試行開始
// ==============================
function startNextTrial() {
    if (currentTrialIndex >= trialOrder.length) {
        finishEvaluation();
        return;
    }

    phase = "ready_fist";
    fistStableTime = null;
    resetStability();
    updateTrialDisplay();
    document.getElementById("phase").textContent = "Fistを構えてください...";
    document.getElementById("feedback").textContent = "";
    document.getElementById("nextBtn").disabled = true;
}

// ==============================
// 試行表示更新
// ==============================
function updateTrialDisplay() {
    if (currentTrialIndex >= trialOrder.length) return;

    const current = trialOrder[currentTrialIndex];
    document.getElementById("trialNum").textContent = currentTrialIndex + 1;
    document.getElementById("target").textContent = `ターゲット: ${current.name}`;
}

// ==============================
// 試行完了処理
// ==============================
function completeTrial(result, latencyMs) {
    const current = trialOrder[currentTrialIndex];

    trialResults.push({
        trialNum: currentTrialIndex + 1,
        sequence: current.name,
        targetFrom: current.from,
        targetTo: current.to,
        result: result,
        latencyMs: latencyMs
    });

    const feedbackEl = document.getElementById("feedback");
    if (result === "success") {
        feedbackEl.textContent = `成功! ${Math.round(latencyMs)}ms`;
        feedbackEl.className = "success";
    } else if (result === "timeout") {
        feedbackEl.textContent = "タイムアウト";
        feedbackEl.className = "fail";
    } else {
        feedbackEl.textContent = `失敗 (${CLASS_NAMES[result]})`;
        feedbackEl.className = "fail";
    }

    currentTrialIndex++;
    phase = "idle";
    saveState();  // リロード対策：状態保存

    if (currentTrialIndex >= trialOrder.length) {
        setTimeout(finishEvaluation, 1000);
    } else {
        document.getElementById("nextBtn").disabled = false;
        document.getElementById("phase").textContent = "「次の試行」を押してください";
    }
}

// ==============================
// 評価完了
// ==============================
function finishEvaluation() {
    evaluationActive = false;
    phase = "idle";
    clearState();  // 状態クリア
    document.getElementById("startBtn").disabled = false;
    document.getElementById("nextBtn").disabled = true;
    document.getElementById("downloadBtn").disabled = false;
    document.getElementById("phase").textContent = "評価完了！";

    // 結果集計
    const resultTable = document.getElementById("resultTable");
    resultTable.innerHTML = `
        <tr>
            <th>ジェスチャ</th>
            <th>成功率</th>
            <th>平均遅延(ms)</th>
        </tr>
    `;

    for (let seq of TARGET_SEQUENCES) {
        const seqResults = trialResults.filter(r => r.targetTo === seq.to);
        const successes = seqResults.filter(r => r.result === "success");
        const successRate = (successes.length / seqResults.length * 100).toFixed(1);

        const latencies = successes.map(r => r.latencyMs);
        const avgLatency = latencies.length > 0
            ? Math.round(latencies.reduce((a, b) => a + b, 0) / latencies.length)
            : "--";

        const row = resultTable.insertRow();
        row.insertCell().textContent = seq.name;
        row.insertCell().textContent = `${successRate}%`;
        row.insertCell().textContent = avgLatency;
    }

    document.getElementById("result").style.display = "block";
}

// ==============================
// CSV ダウンロード
// ==============================
function downloadCSV() {
    let csv = "trial_num,sequence,target_from,target_to,result,latency_ms\n";

    for (let r of trialResults) {
        const latency = r.latencyMs !== null ? r.latencyMs.toFixed(2) : "";
        csv += `${r.trialNum},${r.sequence},${r.targetFrom},${r.targetTo},${r.result},${latency}\n`;
    }

    const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `gesture_evaluation_${new Date().toISOString().slice(0, 19).replace(/[:-]/g, "")}.csv`;
    a.style.display = "none";
    document.body.appendChild(a);
    a.click();

    // クリーンアップ
    setTimeout(() => {
        document.body.removeChild(a);
        URL.revokeObjectURL(url);
    }, 100);
}

// ==============================
// カメラ初期化
// ==============================
async function initCamera() {
    try {
        const stream = await navigator.mediaDevices.getUserMedia({
            video: { facingMode: { exact: "environment" } }
        });
        video.srcObject = stream;
        await new Promise(resolve => video.onloadedmetadata = resolve);
    } catch (err) {
        try {
            const stream = await navigator.mediaDevices.getUserMedia({
                video: { facingMode: "user" }
            });
            video.srcObject = stream;
            await new Promise(resolve => video.onloadedmetadata = resolve);
        } catch (err2) {
            alert("カメラにアクセスできません: " + err2);
        }
    }
}

// ==============================
// MediaPipe Hands
// ==============================
const hands = new Hands({
    locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`
});

hands.setOptions({
    maxNumHands: 1,
    modelComplexity: 1,
    minDetectionConfidence: 0.7,
    minTrackingConfidence: 0.7
});

hands.onResults(async results => {
    if (!results.multiHandLandmarks || results.multiHandLandmarks.length === 0) {
        document.getElementById("currentGesture").textContent = "--";
        document.getElementById("stableGesture").textContent = "--";
        return;
    }

    const landmarks = results.multiHandLandmarks[0];
    const prediction = await predictGesture(landmarks);

    if (prediction === null) return;

    const { stableGesture, isNewStable } = updateStability(prediction);

    document.getElementById("currentGesture").textContent = CLASS_NAMES[prediction];
    document.getElementById("stableGesture").textContent =
        stableGesture !== null ? CLASS_NAMES[stableGesture] : "--";

    // 評価ロジック
    if (!evaluationActive || currentTrialIndex >= trialOrder.length) return;

    const current = trialOrder[currentTrialIndex];

    if (phase === "ready_fist") {
        // Fistが安定するのを待つ
        if (stableGesture === 0) {
            if (fistStableTime === null) {
                fistStableTime = performance.now();
            } else if (performance.now() - fistStableTime >= 500) {
                phase = "waiting_target";
                trialStartTime = performance.now();
                resetStability();
                document.getElementById("phase").textContent =
                    `今すぐ ${CLASS_NAMES[current.to]} に変えてください！`;
                document.getElementById("timer").textContent = `残り: ${TIMEOUT_SECONDS}秒`;
            }
        } else {
            fistStableTime = null;
        }
    } else if (phase === "waiting_target") {
        const elapsed = (performance.now() - trialStartTime) / 1000;
        const remaining = Math.max(0, TIMEOUT_SECONDS - elapsed).toFixed(1);
        document.getElementById("timer").textContent = `残り: ${remaining}秒`;

        // 目標ジェスチャが安定した
        if (isNewStable && stableGesture === current.to) {
            const latency = performance.now() - trialStartTime;
            completeTrial("success", latency);
        }
        // 間違ったジェスチャ
        else if (isNewStable && stableGesture !== 0 && stableGesture !== current.to) {
            completeTrial(stableGesture, null);
        }
        // タイムアウト
        else if (elapsed >= TIMEOUT_SECONDS) {
            completeTrial("timeout", null);
        }
    }
});

// ==============================
// 起動
// ==============================
const camera = new Camera(video, {
    onFrame: async () => { await hands.send({ image: video }); },
    width: 640,
    height: 480
});

async function startApp() {
    await requestWakeLock();  // 画面スリープ・自動リロード防止
    await loadOnnxModel();
    await initCamera();
    camera.start();

    // リロード後の状態復元
    if (loadState()) {
        console.log('状態復元: 試行', currentTrialIndex + 1, '/', trialOrder.length);
        document.getElementById("totalTrials").textContent = trialOrder.length;
        document.getElementById("startBtn").disabled = true;
        document.getElementById("nextBtn").disabled = false;
        updateTrialDisplay();
        document.getElementById("phase").textContent =
            `復元しました（${trialResults.length}回完了）。「次の試行」を押してください`;
        document.getElementById("feedback").textContent = "📱 リロードから復帰";
        document.getElementById("feedback").className = "";
    }
}

startApp();
