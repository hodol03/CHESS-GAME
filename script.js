import { HandLandmarker, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.12/vision_bundle.mjs";

/* =====================================================================
   SKYHAND CHESS
   - Pure JS chess engine (no castling / en passant; pawn auto-queens)
   - Rule-based AI (easy / medium / hard) without material values
   - MediaPipe Hand Landmarker pinch/release control
   ===================================================================== */

/* ---------- Unicode glyphs ----------
   Use the SOLID (filled) glyph series for BOTH colors and let CSS decide the
   look: white = white fill + dark outline, black = solid dark. This keeps high
   contrast on the light board. */
const SOLID = { p: "♟", r: "♜", n: "♞", b: "♝", q: "♛", k: "♚" };
const GLYPH = { w: SOLID, b: SOLID };
const FILES = ["a", "b", "c", "d", "e", "f", "g", "h"];

/* =====================================================================
   GAME STATE
   ===================================================================== */
const game = {
  board: [],            // board[row][col] = {type,color} | null
  turn: "w",            // 'w' = user, 'b' = computer
  level: "easy",
  status: "playing",    // playing | check | checkmate | stalemate
  lastMove: null,       // {from:[r,c], to:[r,c]}
  capturedByWhite: [],  // black pieces white captured
  capturedByBlack: [],
  history: [],          // SAN-ish strings
  selected: null,       // {r,c} currently lifted by user
  legalForSelected: [], // [[r,c],...]
};

function initialBoard() {
  const back = ["r", "n", "b", "q", "k", "b", "n", "r"];
  const b = Array.from({ length: 8 }, () => Array(8).fill(null));
  for (let c = 0; c < 8; c++) {
    b[0][c] = { type: back[c], color: "b" };
    b[1][c] = { type: "p", color: "b" };
    b[6][c] = { type: "p", color: "w" };
    b[7][c] = { type: back[c], color: "w" };
  }
  return b;
}

function cloneBoard(b) {
  return b.map((row) => row.map((p) => (p ? { type: p.type, color: p.color } : null)));
}

const inside = (r, c) => r >= 0 && r < 8 && c >= 0 && c < 8;
const opp = (color) => (color === "w" ? "b" : "w");
const squareName = (r, c) => FILES[c] + (8 - r);

/* =====================================================================
   MOVE GENERATION
   ===================================================================== */

// pseudo-legal moves (ignores own-king-in-check) for one piece
function pseudoMoves(board, r, c) {
  const p = board[r][c];
  if (!p) return [];
  const moves = [];
  const add = (rr, cc) => {
    if (!inside(rr, cc)) return false;
    const t = board[rr][cc];
    if (!t) { moves.push([rr, cc]); return true; }
    if (t.color !== p.color) moves.push([rr, cc]);
    return false; // blocked
  };
  const slide = (dirs) => {
    for (const [dr, dc] of dirs) {
      let rr = r + dr, cc = c + dc;
      while (inside(rr, cc)) {
        const t = board[rr][cc];
        if (!t) moves.push([rr, cc]);
        else { if (t.color !== p.color) moves.push([rr, cc]); break; }
        rr += dr; cc += dc;
      }
    }
  };

  switch (p.type) {
    case "p": {
      const dir = p.color === "w" ? -1 : 1;
      const startRow = p.color === "w" ? 6 : 1;
      // forward
      if (inside(r + dir, c) && !board[r + dir][c]) {
        moves.push([r + dir, c]);
        if (r === startRow && !board[r + 2 * dir][c]) moves.push([r + 2 * dir, c]);
      }
      // captures
      for (const dc of [-1, 1]) {
        const rr = r + dir, cc = c + dc;
        if (inside(rr, cc) && board[rr][cc] && board[rr][cc].color !== p.color) moves.push([rr, cc]);
      }
      break;
    }
    case "n":
      for (const [dr, dc] of [[-2,-1],[-2,1],[-1,-2],[-1,2],[1,-2],[1,2],[2,-1],[2,1]]) add(r + dr, c + dc);
      break;
    case "b": slide([[-1,-1],[-1,1],[1,-1],[1,1]]); break;
    case "r": slide([[-1,0],[1,0],[0,-1],[0,1]]); break;
    case "q": slide([[-1,-1],[-1,1],[1,-1],[1,1],[-1,0],[1,0],[0,-1],[0,1]]); break;
    case "k":
      for (const [dr, dc] of [[-1,-1],[-1,0],[-1,1],[0,-1],[0,1],[1,-1],[1,0],[1,1]]) add(r + dr, c + dc);
      break;
  }
  return moves;
}

function findKing(board, color) {
  for (let r = 0; r < 8; r++)
    for (let c = 0; c < 8; c++)
      if (board[r][c] && board[r][c].type === "k" && board[r][c].color === color) return [r, c];
  return null;
}

// is square (r,c) attacked by `byColor`?
function isAttacked(board, r, c, byColor) {
  for (let i = 0; i < 8; i++)
    for (let j = 0; j < 8; j++) {
      const p = board[i][j];
      if (!p || p.color !== byColor) continue;
      if (p.type === "p") {
        const dir = p.color === "w" ? -1 : 1;
        if (i + dir === r && (j - 1 === c || j + 1 === c)) return true;
      } else {
        for (const [mr, mc] of pseudoMoves(board, i, j)) if (mr === r && mc === c) return true;
      }
    }
  return false;
}

function inCheck(board, color) {
  const k = findKing(board, color);
  if (!k) return false;
  return isAttacked(board, k[0], k[1], opp(color));
}

// apply a move on a board copy (handles capture + promotion)
function makeMove(board, from, to) {
  const b = cloneBoard(board);
  const p = b[from[0]][from[1]];
  b[to[0]][to[1]] = p;
  b[from[0]][from[1]] = null;
  if (p.type === "p" && (to[0] === 0 || to[0] === 7)) p.type = "q"; // auto-queen
  return b;
}

// fully legal moves for a piece (king not left in check)
function legalMoves(board, r, c) {
  const p = board[r][c];
  if (!p) return [];
  return pseudoMoves(board, r, c).filter(([rr, cc]) => {
    const nb = makeMove(board, [r, c], [rr, cc]);
    return !inCheck(nb, p.color);
  });
}

// all legal moves for a color: [{from,to}]
function allLegalMoves(board, color) {
  const out = [];
  for (let r = 0; r < 8; r++)
    for (let c = 0; c < 8; c++)
      if (board[r][c] && board[r][c].color === color)
        for (const to of legalMoves(board, r, c)) out.push({ from: [r, c], to });
  return out;
}

/* =====================================================================
   AI — rule based, no material values
   ===================================================================== */
function pickRandom(arr) { return arr[Math.floor(Math.random() * arr.length)]; }

function chooseAIMove(board, color, level) {
  const moves = allLegalMoves(board, color);
  if (moves.length === 0) return null;

  if (level === "easy") return pickRandom(moves);

  // Annotate each move with rule-based booleans/counts (no piece values).
  const annotated = moves.map((m) => {
    const nb = makeMove(board, m.from, m.to);
    const isCapture = !!board[m.to[0]][m.to[1]];
    const givesCheck = inCheck(nb, opp(color));
    // would the moved piece be capturable on its new square next turn?
    const unsafe = isAttacked(nb, m.to[0], m.to[1], opp(color));
    const mobility = allLegalMoves(nb, color).length;
    return { ...m, isCapture, givesCheck, unsafe, mobility };
  });

  if (level === "medium") {
    // Prefer safe captures, then checks, then any safe move; avoid hanging pieces.
    const safeCaptures = annotated.filter((m) => m.isCapture && !m.unsafe);
    if (safeCaptures.length) return pickRandom(safeCaptures);
    const checks = annotated.filter((m) => m.givesCheck && !m.unsafe);
    if (checks.length) return pickRandom(checks);
    const safe = annotated.filter((m) => !m.unsafe);
    if (safe.length) return pickRandom(safe);
    return pickRandom(annotated);
  }

  // hard: score by check / capture / safety / mobility (counts only, no values)
  let best = [], bestScore = -Infinity;
  for (const m of annotated) {
    let s = 0;
    if (m.isCapture) s += 3;
    if (m.givesCheck) s += 2;
    if (m.unsafe) s -= 4;          // don't hang the moved piece
    else s += 1;                   // staying safe is good
    s += m.mobility * 0.04;        // keep options open
    if (s > bestScore) { bestScore = s; best = [m]; }
    else if (s === bestScore) best.push(m);
  }
  return pickRandom(best);
}

/* =====================================================================
   DOM REFERENCES
   ===================================================================== */
const $ = (id) => document.getElementById(id);
const boardEl = $("board");
const cells = []; // cells[r][c] -> element

const dbg = {
  mp: $("dbg-mp"), cam: $("dbg-cam"), hands: $("dbg-hands"),
  gesture: $("dbg-gesture"), cursor: $("dbg-cursor"), hold: $("dbg-hold"), err: $("dbg-err"),
};

/* =====================================================================
   BOARD RENDERING
   ===================================================================== */
function buildBoard() {
  boardEl.innerHTML = "";
  cells.length = 0;
  for (let r = 0; r < 8; r++) {
    const row = [];
    for (let c = 0; c < 8; c++) {
      const cell = document.createElement("div");
      cell.className = "cell " + ((r + c) % 2 === 0 ? "light" : "dark");
      cell.dataset.r = r; cell.dataset.c = c;
      if (c === 0) {
        const rk = document.createElement("span"); rk.className = "coord rank"; rk.textContent = 8 - r; cell.appendChild(rk);
      }
      if (r === 7) {
        const fl = document.createElement("span"); fl.className = "coord file"; fl.textContent = FILES[c]; cell.appendChild(fl);
      }
      boardEl.appendChild(cell);
      row.push(cell);
    }
    cells.push(row);
  }
}

function renderPieces() {
  for (let r = 0; r < 8; r++) {
    for (let c = 0; c < 8; c++) {
      const cell = cells[r][c];
      const existing = cell.querySelector(".piece");
      if (existing) existing.remove();
      const p = game.board[r][c];
      if (p) {
        const span = document.createElement("span");
        span.className = "piece " + (p.color === "w" ? "white" : "black");
        span.textContent = GLYPH[p.color][p.type];
        if (game.selected && game.selected.r === r && game.selected.c === c) span.classList.add("lifted");
        cell.appendChild(span);
      }
    }
  }
}

function clearHighlights() {
  for (let r = 0; r < 8; r++)
    for (let c = 0; c < 8; c++)
      cells[r][c].classList.remove("move-dot", "capture-dot", "selected", "last-move", "cursor-over", "in-check");
}

function renderHighlights() {
  clearHighlights();
  // last move
  if (game.lastMove) {
    const { from, to } = game.lastMove;
    cells[from[0]][from[1]].classList.add("last-move");
    cells[to[0]][to[1]].classList.add("last-move");
  }
  // check
  if (game.status === "check" || game.status === "checkmate") {
    const k = findKing(game.board, game.turn);
    if (k) cells[k[0]][k[1]].classList.add("in-check");
  }
  // selection + legal targets
  if (game.selected) {
    cells[game.selected.r][game.selected.c].classList.add("selected");
    for (const [r, c] of game.legalForSelected) {
      cells[r][c].classList.add(game.board[r][c] ? "capture-dot" : "move-dot");
    }
  }
}

/* =====================================================================
   STATUS / PANELS
   ===================================================================== */
function updateStatusUI() {
  $("turn-indicator").textContent = game.turn === "w" ? "WHITE" : "BLACK";
  const ci = $("check-indicator");
  ci.className = "value";
  if (game.status === "checkmate") { ci.textContent = "CHECKMATE"; ci.classList.add("mate"); }
  else if (game.status === "stalemate") { ci.textContent = "STALEMATE"; }
  else if (game.status === "check") { ci.textContent = "CHECK"; ci.classList.add("check"); }
  else ci.textContent = "—";
}

function renderCaptured() {
  const w = $("captured-by-white"), b = $("captured-by-black");
  w.innerHTML = ""; b.innerHTML = "";
  for (const p of game.capturedByWhite) {
    const s = document.createElement("span"); s.className = "cap"; s.textContent = GLYPH.b[p]; w.appendChild(s);
  }
  for (const p of game.capturedByBlack) {
    const s = document.createElement("span"); s.className = "cap white"; s.textContent = GLYPH.w[p]; b.appendChild(s);
  }
}

function renderMoveLog() {
  const log = $("move-log");
  log.innerHTML = "";
  for (let i = 0; i < game.history.length; i += 2) {
    const num = document.createElement("span"); num.className = "mv-num"; num.textContent = i / 2 + 1 + ".";
    const wm = document.createElement("span"); wm.className = "mv"; wm.textContent = game.history[i] || "";
    const bm = document.createElement("span"); bm.className = "mv"; bm.textContent = game.history[i + 1] || "";
    log.appendChild(num); log.appendChild(wm); log.appendChild(bm);
  }
  log.scrollTop = log.scrollHeight;
}

function setMessage(text, kind = "") {
  const el = $("game-message");
  el.textContent = text;
  el.className = "game-message" + (kind ? " " + kind : "");
}

function moveSAN(piece, from, to, captured, board) {
  const pieceLetter = piece.type === "p" ? "" : piece.type.toUpperCase();
  const cap = captured ? "x" : "";
  const dest = squareName(to[0], to[1]);
  const fromSq = piece.type === "p" && captured ? FILES[from[1]] : "";
  let suffix = "";
  const promo = piece.type === "p" && (to[0] === 0 || to[0] === 7) ? "=Q" : "";
  return pieceLetter + fromSq + cap + dest + promo + suffix;
}

/* =====================================================================
   MAKE A MOVE (real game) + turn flow
   ===================================================================== */
function applyMove(from, to) {
  const piece = game.board[from[0]][from[1]];
  const target = game.board[to[0]][to[1]];

  if (target) {
    if (target.color === "b") game.capturedByWhite.push(target.type);
    else game.capturedByBlack.push(target.type);
  }

  // move + promotion
  game.board[to[0]][to[1]] = piece;
  game.board[from[0]][from[1]] = null;
  let promoted = false;
  if (piece.type === "p" && (to[0] === 0 || to[0] === 7)) { piece.type = "q"; promoted = true; }

  game.lastMove = { from, to };

  // SAN
  let san = moveSAN(piece, from, to, target, game.board);

  // switch turn
  game.turn = opp(game.turn);

  // status for new side to move
  const moverColor = opp(game.turn);
  const checkNow = inCheck(game.board, game.turn);
  const anyMoves = allLegalMoves(game.board, game.turn).length > 0;

  if (checkNow && !anyMoves) { game.status = "checkmate"; san += "#"; }
  else if (!checkNow && !anyMoves) { game.status = "stalemate"; }
  else if (checkNow) { game.status = "check"; san += "+"; }
  else game.status = "playing";

  game.history.push(san);

  renderPieces();
  renderHighlights();
  updateStatusUI();
  renderCaptured();
  renderMoveLog();
  return { san, promoted, moverColor };
}

function announceEndIfAny() {
  if (game.status === "checkmate") {
    const winner = game.turn === "w" ? "검은색(컴퓨터)" : "흰색(당신)";
    setMessage(`체크메이트! ${winner} 승리`, "win");
    return true;
  }
  if (game.status === "stalemate") { setMessage("스테일메이트 — 무승부", "win"); return true; }
  if (game.status === "check") { setMessage("체크!", "error"); return false; }
  return false;
}

/* =====================================================================
   COMPUTER TURN
   ===================================================================== */
let aiThinking = false;
function computerTurn() {
  if (game.turn !== "b" || game.status === "checkmate" || game.status === "stalemate") return;
  aiThinking = true;
  setMessage("컴퓨터가 생각 중…");
  setTimeout(() => {
    const mv = chooseAIMove(game.board, "b", game.level);
    if (!mv) { aiThinking = false; return; }
    const fromPiece = game.board[mv.from[0]][mv.from[1]];
    const targetExists = !!game.board[mv.to[0]][mv.to[1]];
    const res = applyMove(mv.from, mv.to);
    $("computer-move").innerHTML =
      `컴퓨터: <b>${GLYPH.b[fromPiece.type === "q" && res.promoted ? "p" : fromPiece.type] || ""} ${squareName(mv.from[0], mv.from[1])} → ${squareName(mv.to[0], mv.to[1])}</b>${targetExists ? " (잡기)" : ""}`;
    aiThinking = false;
    if (!announceEndIfAny()) {
      if (game.status === "check") setMessage("체크! 킹을 보호하세요", "error");
      else setMessage("당신의 차례입니다");
    }
  }, 550);
}

/* =====================================================================
   USER PIECE INTERACTION (driven by gestures)
   ===================================================================== */
function selectPiece(r, c) {
  const p = game.board[r][c];
  if (!p || p.color !== "w") return false;
  if (game.turn !== "w" || aiThinking) return false;
  if (game.status === "checkmate" || game.status === "stalemate") return false;
  game.selected = { r, c };
  game.legalForSelected = legalMoves(game.board, r, c);
  renderPieces();
  renderHighlights();
  setMessage(game.legalForSelected.length ? "이동할 칸으로 옮긴 뒤 손을 펴세요" : "이동할 수 있는 칸이 없습니다");
  return true;
}

function cancelSelection(reason) {
  if (!game.selected) return;
  game.selected = null;
  game.legalForSelected = [];
  renderPieces();
  renderHighlights();
  if (reason) setMessage(reason);
}

function dropPiece(r, c) {
  if (!game.selected) return;
  const from = [game.selected.r, game.selected.c];
  const legal = game.legalForSelected.some(([rr, cc]) => rr === r && cc === c);
  if (!legal) {
    cancelSelection("Invalid Move — 제자리로 돌아갑니다");
    $("game-message").classList.add("error");
    return;
  }
  game.selected = null;
  game.legalForSelected = [];
  const res = applyMove(from, [r, c]);
  if (!announceEndIfAny()) {
    setMessage("컴퓨터 차례");
    computerTurn();
  }
}

/* =====================================================================
   NEW GAME
   ===================================================================== */
function newGame() {
  game.board = initialBoard();
  game.turn = "w";
  game.status = "playing";
  game.lastMove = null;
  game.capturedByWhite = [];
  game.capturedByBlack = [];
  game.history = [];
  game.selected = null;
  game.legalForSelected = [];
  aiThinking = false;
  renderPieces();
  renderHighlights();
  updateStatusUI();
  renderCaptured();
  renderMoveLog();
  $("computer-move").textContent = "—";
  setMessage("새 게임 — 흰색(당신) 차례");
}

/* =====================================================================
   HAND CURSOR → BOARD MAPPING + GESTURE STATE MACHINE
   ===================================================================== */
const cursorEl = $("hand-cursor");
const dragEl = $("drag-piece");

let cursor = { x: -100, y: -100, active: false };
let smooth = { x: -100, y: -100 };
let isPinching = false;
let overCell = null; // {r,c}

const PINCH_ON = 0.45;   // ratio below -> pinch
const PINCH_OFF = 0.65;  // ratio above -> release (hysteresis)

function dist(a, b) { return Math.hypot(a.x - b.x, a.y - b.y); }

function updateCursorVisual() {
  cursorEl.style.left = smooth.x + "px";
  cursorEl.style.top = smooth.y + "px";
  cursorEl.classList.toggle("pinch", isPinching);
  if (game.selected) {
    const p = game.board[game.selected.r][game.selected.c];
    if (p) {
      dragEl.textContent = GLYPH[p.color][p.type];
      dragEl.className = "drag-piece";
      dragEl.style.left = smooth.x + "px";
      dragEl.style.top = smooth.y + "px";
      dragEl.classList.remove("hidden");
    }
  } else {
    dragEl.classList.add("hidden");
  }
}

function cellFromPoint(x, y) {
  const el = document.elementFromPoint(x, y);
  if (!el) return null;
  const cell = el.closest(".cell");
  if (!cell) return null;
  return { r: +cell.dataset.r, c: +cell.dataset.c };
}

function highlightCursorCell(cellPos) {
  for (let r = 0; r < 8; r++)
    for (let c = 0; c < 8; c++)
      cells[r][c].classList.remove("cursor-over");
  if (cellPos) cells[cellPos.r][cellPos.c].classList.add("cursor-over");
}

function onPinchStart() {
  if (game.selected) return;
  if (overCell) {
    const ok = selectPiece(overCell.r, overCell.c);
    if (ok) dbg.hold.textContent = squareName(overCell.r, overCell.c);
  }
}

function onPinchEnd() {
  if (game.selected) {
    if (overCell) dropPiece(overCell.r, overCell.c);
    else cancelSelection("손을 놓을 위치가 칸 밖입니다 — 제자리로");
    dbg.hold.textContent = "없음";
  }
}

// called every frame with the active hand (or null)
function processHand(landmarks) {
  if (!landmarks) {
    // hand lost
    if (cursor.active) {
      cursor.active = false;
      cursorEl.classList.add("hidden");
      dragEl.classList.add("hidden");
      if (game.selected) cancelSelection("손 인식 끊김 — 말을 제자리로");
      if (isPinching) { isPinching = false; setGestureBadge(false); }
      highlightCursorCell(null);
      overCell = null;
      dbg.cursor.textContent = "—";
      $("cursor-pos").textContent = "—";
    }
    return;
  }

  cursor.active = true;
  cursorEl.classList.remove("hidden");

  const thumb = landmarks[4];
  const index = landmarks[8];
  const wrist = landmarks[0];
  const indexMcp = landmarks[5];

  // cursor anchor = midpoint of thumb & index tips, mirrored x
  const ax = (thumb.x + index.x) / 2;
  const ay = (thumb.y + index.y) / 2;
  const px = (1 - ax) * window.innerWidth;
  const py = ay * window.innerHeight;
  cursor.x = px; cursor.y = py;

  // smooth (low-pass)
  smooth.x += (px - smooth.x) * 0.4;
  smooth.y += (py - smooth.y) * 0.4;

  // pinch ratio: thumb-index distance normalized by hand size
  const ref = dist(wrist, indexMcp) || 0.0001;
  const ratio = dist(thumb, index) / ref;

  const wasPinch = isPinching;
  if (!isPinching && ratio < PINCH_ON) isPinching = true;
  else if (isPinching && ratio > PINCH_OFF) isPinching = false;

  // locate cell under cursor (hide overlays so elementFromPoint hits the board)
  const cp = cellFromPoint(smooth.x, smooth.y);
  overCell = cp;
  highlightCursorCell(game.selected ? null : cp); // while dragging keep target subtle via move dots

  updateCursorVisual();
  setGestureBadge(isPinching);

  // edge transitions
  if (!wasPinch && isPinching) onPinchStart();
  if (wasPinch && !isPinching) onPinchEnd();

  // debug
  dbg.gesture.textContent = isPinching ? "집기" : "떼기";
  $("gesture-badge").textContent = isPinching ? "집기" : "떼기";
  const posTxt = cp ? squareName(cp.r, cp.c) : "판 밖";
  dbg.cursor.textContent = posTxt + " (" + ratio.toFixed(2) + ")";
  $("cursor-pos").textContent = posTxt;
}

function setGestureBadge(pinch) {
  const badge = $("gesture-badge");
  badge.classList.toggle("pinch", pinch);
  badge.textContent = pinch ? "집기" : "떼기";
}

/* =====================================================================
   MEDIAPIPE HAND LANDMARKER
   ===================================================================== */
let handLandmarker = null;
let video = $("webcam");
let overlayCanvas = $("overlay");
let octx = overlayCanvas.getContext("2d");
let rafId = null;
let lastVideoTime = -1;

const HAND_CONNECTIONS = [
  [0,1],[1,2],[2,3],[3,4],
  [0,5],[5,6],[6,7],[7,8],
  [5,9],[9,10],[10,11],[11,12],
  [9,13],[13,14],[14,15],[15,16],
  [13,17],[17,18],[18,19],[19,20],
  [0,17],
];

async function initMediaPipe() {
  try {
    dbg.mp.textContent = "로딩중";
    const vision = await FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.12/wasm"
    );
    handLandmarker = await HandLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath:
          "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        delegate: "GPU",
      },
      runningMode: "VIDEO",
      numHands: 1,
    });
    dbg.mp.textContent = "준비됨";
  } catch (e) {
    dbg.mp.textContent = "실패";
    dbg.err.textContent = "MediaPipe: " + e.message;
    console.error(e);
  }
}

async function startCamera() {
  try {
    dbg.cam.textContent = "요청중";
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();
    dbg.cam.textContent = "허용됨";
    overlayCanvas.width = video.videoWidth || 640;
    overlayCanvas.height = video.videoHeight || 480;
    predictLoop();
  } catch (e) {
    dbg.cam.textContent = "거부됨";
    dbg.err.textContent = "Camera: " + e.message;
    setMessage("웹캠을 사용할 수 없습니다 — 마우스로도 플레이할 수 있습니다", "error");
    console.error(e);
  }
}

function drawLandmarks(landmarks) {
  octx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
  if (!landmarks) return;
  const W = overlayCanvas.width, H = overlayCanvas.height;
  octx.lineWidth = 2;
  octx.strokeStyle = "rgba(255,255,255,0.85)";
  for (const [a, b] of HAND_CONNECTIONS) {
    octx.beginPath();
    octx.moveTo(landmarks[a].x * W, landmarks[a].y * H);
    octx.lineTo(landmarks[b].x * W, landmarks[b].y * H);
    octx.stroke();
  }
  for (let i = 0; i < landmarks.length; i++) {
    const lm = landmarks[i];
    octx.beginPath();
    octx.arc(lm.x * W, lm.y * H, i === 4 || i === 8 ? 6 : 3, 0, Math.PI * 2);
    octx.fillStyle = i === 4 || i === 8 ? "#fff" : "rgba(255,255,255,0.6)";
    octx.fill();
    if (i === 4 || i === 8) { octx.lineWidth = 2; octx.strokeStyle = "#111"; octx.stroke(); }
  }
}

function predictLoop() {
  rafId = requestAnimationFrame(predictLoop);
  if (!handLandmarker || video.readyState < 2) return;

  const now = performance.now();
  if (video.currentTime === lastVideoTime) return;
  lastVideoTime = video.currentTime;

  let result;
  try {
    result = handLandmarker.detectForVideo(video, now);
  } catch (e) {
    dbg.err.textContent = "detect: " + e.message;
    return;
  }

  const hands = result.landmarks ? result.landmarks.length : 0;
  dbg.hands.textContent = hands;
  $("hand-count").textContent = hands;

  if (hands > 0) {
    const lm = result.landmarks[0];
    drawLandmarks(lm);
    processHand(lm);
  } else {
    drawLandmarks(null);
    processHand(null);
  }
}

/* =====================================================================
   MOUSE FALLBACK (works even without webcam)
   ===================================================================== */
function setupMouseFallback() {
  let mouseSelected = false;
  boardEl.addEventListener("click", (e) => {
    const cell = e.target.closest(".cell");
    if (!cell) return;
    const r = +cell.dataset.r, c = +cell.dataset.c;
    if (!game.selected) {
      selectPiece(r, c);
    } else {
      dropPiece(r, c);
    }
  });
}

/* =====================================================================
   WIRING
   ===================================================================== */
function selectLevel(level, btn) {
  game.level = level;
  document.querySelectorAll(".diff-btn").forEach((b) => b.classList.remove("active"));
  if (btn) btn.classList.add("active");
  $("level-indicator").textContent = level === "easy" ? "초급" : level === "medium" ? "중급" : "고급";
}

$("difficulty-row").addEventListener("click", (e) => {
  const btn = e.target.closest(".diff-btn");
  if (!btn) return;
  selectLevel(btn.dataset.level, btn);
});

$("btn-new-game").addEventListener("click", newGame);
$("btn-howto").addEventListener("click", () => $("howto-modal").classList.remove("hidden"));
$("btn-howto-close").addEventListener("click", () => $("howto-modal").classList.add("hidden"));

let gameStarted = false;
$("btn-start").addEventListener("click", async () => {
  $("start-screen").classList.add("hidden");
  $("game").classList.remove("hidden");
  if (gameStarted) return;
  gameStarted = true;
  buildBoard();
  newGame();
  setupMouseFallback();
  await initMediaPipe();
  await startCamera();
});

// build board behind the start screen so layout is ready
game.board = initialBoard();
buildBoard();
renderPieces();
