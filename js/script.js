const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");
ctx.lineWidth = 40;

// UI要素の取得
const penBtn = document.getElementById("penBtn");
const eraseBtn = document.getElementById("eraseBtn");
const colorPicker = document.getElementById("colorPicker");
const currentModeSpan = document.getElementById("currentMode");
const clearBtn = document.getElementById("clearBtn");
const leftGestureSpan = document.getElementById("leftGesture");
const gestureStackSpan = document.getElementById("gestureStack");

// 描画色の管理
let currentColor = colorPicker.value;

// ==============================
// ジェスチャー定義
// ==============================
const CLASS_NAMES = ["Fist", "Hand Open", "V Sign", "OK Sign", "Pointing Up", "Thumbs Up"];

// 連続ジェスチャー アクション定義
const GESTURE_SEQUENCES = {
    "0,1": { action: "clearCanvas", label: "全消し" },    // Fist → Hand Open
    "0,2": { action: "eraserMode", label: "消しゴム" },   // Fist → V Sign
    "0,5": { action: "penMode", label: "ペン" }           // Fist → Thumbs Up
};

// ==============================
// 連続ジェスチャー認識クラス
// ==============================
class ContinuousGestureRecognizer {
    constructor(stabilityThreshold = 5) {
        this.stabilityThreshold = stabilityThreshold;
        this.frameHistory = [];
        this.stableGestureStack = [];
        this.currentStableGesture = null;
    }

    update(prediction) {
        this.frameHistory.push(prediction);
        if (this.frameHistory.length > 10) {
            this.frameHistory.shift();
        }

        if (this.frameHistory.length < this.stabilityThreshold) {
            return { prediction, stableGesture: null, triggeredAction: null };
        }

        // 直近Nフレームが全て同じかチェック
        const recentFrames = this.frameHistory.slice(-this.stabilityThreshold);
        const isStable = recentFrames.every(g => g === recentFrames[0]);

        let triggeredAction = null;

        if (isStable) {
            const dominantGesture = recentFrames[0];

            // 新しい安定ジェスチャが検出された
            if (this.currentStableGesture !== dominantGesture) {
                const previousStable = this.currentStableGesture;
                this.currentStableGesture = dominantGesture;

                // 遷移パターンをチェック
                if (previousStable !== null) {
                    this.stableGestureStack.push(previousStable);

                    const transitionKey = `${previousStable},${dominantGesture}`;
                    if (GESTURE_SEQUENCES[transitionKey]) {
                        triggeredAction = GESTURE_SEQUENCES[transitionKey];
                        console.log(`遷移検出: ${CLASS_NAMES[previousStable]} → ${CLASS_NAMES[dominantGesture]} → ${triggeredAction.label}`);

                        // スタックをクリア
                        this.stableGestureStack = [];
                        this.frameHistory = [];
                    }
                }

                return { prediction, stableGesture: dominantGesture, triggeredAction };
            }
        }

        return { prediction, stableGesture: this.currentStableGesture, triggeredAction };
    }

    getStackDisplay() {
        if (this.stableGestureStack.length === 0 && this.currentStableGesture === null) {
            return "[]";
        }

        const stackNames = this.stableGestureStack.map(g => CLASS_NAMES[g]);
        if (this.currentStableGesture !== null) {
            stackNames.push(`*${CLASS_NAMES[this.currentStableGesture]}*`);
        }
        return `[${stackNames.join(" → ")}]`;
    }
}

// ==============================
// アクション実行
// ==============================
function executeGestureAction(action) {
    switch (action.action) {
        case "clearCanvas":
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            prevPoint = null;
            console.log("全消し実行");
            break;
        case "eraserMode":
            ctx.globalCompositeOperation = "destination-out";
            ctx.lineWidth = 80;
            currentModeSpan.textContent = "消しゴム";
            prevPoint = null;
            console.log("消しゴムモード");
            break;
        case "penMode":
            ctx.globalCompositeOperation = "source-over";
            ctx.lineWidth = 40;
            currentModeSpan.textContent = "ペン";
            prevPoint = null;
            console.log("ペンモード");
            break;
    }
}

// ==============================
// モード切り替えロジック（ボタン/キーボード）
// ==============================
penBtn.addEventListener("click", () => {
    ctx.globalCompositeOperation = "source-over";
    ctx.lineWidth = 40;
    currentModeSpan.textContent = "ペン";
    prevPoint = null;
});

eraseBtn.addEventListener("click", () => {
    ctx.globalCompositeOperation = "destination-out";
    ctx.lineWidth = 80;
    currentModeSpan.textContent = "消しゴム";
    prevPoint = null;
});

clearBtn.addEventListener("click", () => {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    prevPoint = null;
});

colorPicker.addEventListener("input", (event) => {
    currentColor = event.target.value;
});

document.addEventListener("keydown", (event) => {
    if (event.key === "p") {
        ctx.globalCompositeOperation = "source-over";
        ctx.lineWidth = 40;
        currentModeSpan.textContent = "ペン";
        prevPoint = null;
    } else if (event.key === "e") {
        ctx.globalCompositeOperation = "destination-out";
        ctx.lineWidth = 80;
        currentModeSpan.textContent = "消しゴム";
        prevPoint = null;
    } else if (event.key === "a") {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        prevPoint = null;
    }
});

// ==============================
// 描画関連
// ==============================
let emaPoint = { x: null, y: null };
const alpha = 0.2;
let prevPoint = null;

function drawLine(x, y) {
    if (emaPoint.x === null) {
        emaPoint.x = x;
        emaPoint.y = y;
    } else {
        emaPoint.x = alpha * x + (1 - alpha) * emaPoint.x;
        emaPoint.y = alpha * y + (1 - alpha) * emaPoint.y;
    }

    if (prevPoint) {
        ctx.beginPath();
        ctx.moveTo(prevPoint.x, prevPoint.y);
        ctx.lineTo(emaPoint.x, emaPoint.y);
        ctx.strokeStyle = currentColor;
        ctx.lineCap = "round";
        ctx.stroke();
    }

    prevPoint = { x: emaPoint.x, y: emaPoint.y };
}

// ==============================
// ONNX推論セッション
// ==============================
let onnxSession = null;
const gestureRecognizer = new ContinuousGestureRecognizer(5);

async function loadOnnxModel() {
    try {
        onnxSession = await ort.InferenceSession.create('/models/gesture_mlp.onnx');
        console.log("ONNXモデル読み込み完了");
    } catch (e) {
        console.error("ONNXモデル読み込みエラー:", e);
    }
}

async function predictGesture(landmarks) {
    if (!onnxSession) return null;

    // 21ランドマーク × 3座標 = 63次元
    const inputData = new Float32Array(63);
    for (let i = 0; i < 21; i++) {
        inputData[i * 3] = landmarks[i].x;
        inputData[i * 3 + 1] = landmarks[i].y;
        inputData[i * 3 + 2] = landmarks[i].z;
    }

    const inputTensor = new ort.Tensor('float32', inputData, [1, 63]);
    const results = await onnxSession.run({ input: inputTensor });
    const output = results.output.data;

    // argmax
    let maxIdx = 0;
    for (let i = 1; i < output.length; i++) {
        if (output[i] > output[maxIdx]) maxIdx = i;
    }
    return maxIdx;
}

// ==============================
// カメラ初期化
// ==============================
async function initCamera() {
    try {
        const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: { exact: "environment" } } });
        video.srcObject = stream;
        await new Promise(resolve => video.onloadedmetadata = resolve);
    } catch (err) {
        // リアカメラが失敗したらフロントカメラを試す
        try {
            const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user" } });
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
    locateFile: (file) => {
        return `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`;
    }
});

hands.setOptions({
    maxNumHands: 2,
    modelComplexity: 1,
    minDetectionConfidence: 0.7,
    minTrackingConfidence: 0.7
});

hands.onResults(async results => {
    // デバッグ: フレームごとの検出状況
    console.log(`フレーム処理: 手の数=${results.multiHandLandmarks ? results.multiHandLandmarks.length : 0}`);

    if (results.multiHandLandmarks && results.multiHandLandmarks.length > 0 &&
        results.multiHandedness && results.multiHandedness.length > 0) {
        for (let i = 0; i < results.multiHandLandmarks.length; i++) {
            const landmarks = results.multiHandLandmarks[i];
            const handedness = results.multiHandedness[i];

            // handednessが存在しない場合はスキップ
            if (!handedness || !handedness.label) {
                continue;
            }

            const label = handedness.label;
            console.log(`手${i}: label=${label}`);

            // カメラミラー表示のため Left/Right が反転している
            // 実際の右手 = MediaPipeの "Left"
            // 実際の左手 = MediaPipeの "Right"

            if (label === "Left") {
                console.log("右手検出 → 描画処理");
                // 実際の右手 → 描画に使用
                let drawX = canvas.width - (landmarks[8].x * canvas.width);
                const drawY = landmarks[8].y * canvas.height;

                // ピンチ判定（親指と中指）
                const thumbTip = {
                    x: canvas.width - (landmarks[4].x * canvas.width),
                    y: landmarks[4].y * canvas.height
                };
                const middlePip = {
                    x: canvas.width - (landmarks[10].x * canvas.width),
                    y: landmarks[10].y * canvas.height
                };

                const distance = Math.sqrt(
                    Math.pow(thumbTip.x - middlePip.x, 2) +
                    Math.pow(thumbTip.y - middlePip.y, 2)
                );

                const pinchThreshold = 75;

                if (distance < pinchThreshold) {
                    drawLine(drawX, drawY);
                } else {
                    prevPoint = null;
                    emaPoint = { x: null, y: null };  // EMAもリセット
                }
            } else if (label === "Right") {
                // 実際の左手 → ジェスチャー認識
                const prediction = await predictGesture(landmarks);

                if (prediction !== null) {
                    const { stableGesture, triggeredAction } = gestureRecognizer.update(prediction);

                    // UI更新
                    leftGestureSpan.textContent = CLASS_NAMES[prediction];
                    gestureStackSpan.textContent = gestureRecognizer.getStackDisplay();

                    // アクション実行
                    if (triggeredAction) {
                        executeGestureAction(triggeredAction);
                    }
                }
            }
        }
    } else {
        prevPoint = null;
    }
});

// ==============================
// アプリ起動
// ==============================
const camera = new Camera(video, {
    onFrame: async () => { await hands.send({ image: video }); },
    width: 640,
    height: 480
});

async function startApp() {
    await loadOnnxModel();
    await initCamera();
    camera.start();
}

startApp();