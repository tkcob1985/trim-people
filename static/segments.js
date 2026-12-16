// 監視カメラデータ削減  Copyright (C) 2026 karry(tkcob)
// SPDX-License-Identifier: AGPL-3.0-or-later  (全文は LICENSE。このプログラムは無保証です)
// 残す区間の計算(本番画面・比較画面の共通部品)。trim_people.py の hit_times / build_segments と同じ判定。
// 片方を変えたら trim_people.py もそろえる(tests/test_segments.py が同じ結果になるか確かめる)。
// ブラウザでは window.TPSeg、テストでは JavaScript だけの環境(node / osascript)で読み込む。
(function (root) {
  // COCO のクラス ID → 種類(trim_people.py の CATEGORIES と同じ)
  const CLASS_CAT = {};
  [0].forEach(c => CLASS_CAT[c] = 'p');
  [14, 15, 16, 17, 18, 19, 20, 21, 22, 23].forEach(c => CLASS_CAT[c] = 'a');
  [1, 2, 3, 4, 5, 6, 7, 8].forEach(c => CLASS_CAT[c] = 'v');
  // 種類ごとの名前(trim_people.py の CLASS_NAMES と同じ)
  const CLASS_NAME = { 0: '人', 1: '自転車', 2: '車', 3: 'バイク', 4: '飛行機', 5: 'バス', 6: '電車', 7: 'トラック', 8: '船',
    14: '鳥', 15: '猫', 16: '犬', 17: '馬', 18: '羊', 19: '牛', 20: '象', 21: '熊', 22: 'シマウマ', 23: 'キリン' };
  // 詳細設定で「数えない」にした種類(0.9.136)。動物・乗り物の種類だけ。trim_people.set_class_off と同じ
  let CLASS_OFF = new Set();
  const setClassOff = ids => { CLASS_OFF = new Set((ids || []).map(Number).filter(c => CLASS_CAT[c] === 'a' || CLASS_CAT[c] === 'v')); return [...CLASS_OFF].sort((a, b) => a - b); };
  // 以前の解析結果は人。数えない種類・対象外は ''
  const boxCat = b => b.length > 5 ? (CLASS_OFF.has(b[5]) ? '' : (CLASS_CAT[b[5]] || '')) : 'p';

  // 点が多角形(pts = [[x, y], ...])の中か(交差の数で調べる)。trim_people.in_poly と同じ計算
  function inPoly(x, y, pts) {
    let inside = false;
    for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
      const [xi, yi] = pts[i], [xj, yj] = pts[j];
      if ((yi > y) !== (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi) inside = !inside;
    }
    return inside;
  }
  // 検出する範囲(0〜1)。空なら画面全体。1 つは四角 [x1, y1, x2, y2](0.9.70 まで)か多角形 [[x, y], ...](0.9.71 から)。
  // pt: 枠のどこで判断するか。'center'(枠の中心)/ 'foot'(足元 = 枠の下の辺の真ん中)。trim_people.in_roi と同じ
  function inRoi(b, roi, pt) {
    if (!roi || !roi.length) return true;
    const cx = (b[0] + b[2]) / 2, cy = pt === 'foot' ? b[3] : (b[1] + b[3]) / 2;
    return roi.some(r => Array.isArray(r[0]) ? inPoly(cx, cy, r) : cx >= r[0] && cx <= r[2] && cy >= r[1] && cy <= r[3]);
  }
  // 無視する範囲(0.9.84): 枠の 4 つの角がすべて同じ範囲の中なら外す(範囲より大きく写る人は外さない)。trim_people.in_ignore と同じ
  const inRegion = (x, y, r) => Array.isArray(r[0]) ? inPoly(x, y, r) : x >= r[0] && x <= r[2] && y >= r[1] && y <= r[3];
  function inIgnore(b, ex) {
    if (!ex || !ex.length) return false;
    const c = [[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]];
    return ex.some(r => c.every(([x, y]) => inRegion(x, y, r)));
  }
  // 種類ごとのしきい値: p.conf = 人、p.conf_a = 動物、p.conf_v = 乗り物(無ければ人と同じ)
  const confFor = (p, cat) => { const v = cat === 'p' ? undefined : p['conf_' + cat]; return v === undefined || v === null ? p.conf : v; };
  // roi を省くと p.roi を使う(比較画面は本番の範囲を渡す)
  const boxOk = (b, p, roi) => boxCat(b) !== '' && p.targets.includes(boxCat(b)) && b[4] >= confFor(p, boxCat(b))
    && (b[2] - b[0]) * (b[3] - b[1]) >= p.minbox && inRoi(b, roi === undefined ? p.roi : roi, p.roi_pt) && !inIgnore(b, p.roi_ex);

  // 止まっている乗り物を無視(0.9.188): 前後 STILL_SEC 秒以内の別の時刻に、重なり STILL_IOU 以上の乗り物の枠があれば
  // その枠を数えない(最初と今回のどちらも)。trim_people.still_boxes と同じ。結果は解析結果ごとに覚えておく
  const STILL_SEC = 30, STILL_IOU = 0.8;
  function iou(a, b) {
    const ix = Math.min(a[2], b[2]) - Math.max(a[0], b[0]), iy = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
    if (ix <= 0 || iy <= 0) return 0;
    const i = ix * iy, u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i;
    return u > 0 ? i / u : 0;
  }
  const stillCache = new WeakMap();
  function stillSet(det) {
    const key = [...CLASS_OFF].join(',');                 // 数えない種類が変わったら作り直す
    const c = stillCache.get(det);
    if (c && c.key === key) return c.set;
    const S = det.samples, out = new Set();
    const veh = S.map(s => s.boxes.map((b, k) => [k, b]).filter(([, b]) => boxCat(b) === 'v'));
    for (let i = 0; i < S.length; i++) {
      if (!veh[i].length) continue;
      for (let j = i + 1; j < S.length && S[j].t - S[i].t <= STILL_SEC; j++)
        for (const [k, b] of veh[i]) for (const [k2, b2] of veh[j])
          if (iou(b, b2) >= STILL_IOU) { out.add(i + ':' + k); out.add(j + ':' + k2); }
    }
    stillCache.set(det, { key, set: out });
    return out;
  }

  // 残す対象のサンプル。kind: 'obj'(検出) / 'motion'(動きのみで残る)。best は表示用の強さ(0〜1)
  function hits(det, p, roi) {
    const out = new Map();
    const still = p.still_v && p.targets.includes('v') ? stillSet(det) : null;
    if (p.motion !== 'only') det.samples.forEach((s, i) => {
      const b = s.boxes.filter((x, k) => boxOk(x, p, roi) && !(still && still.has(i + ':' + k)));
      if (b.length) out.set(s.t, { t: s.t, best: Math.max(...b.map(x => x[4])), kind: 'obj' });
    });
    if (p.motion !== 'off') for (const [t, sc] of det.motion || [])
      if (sc >= p.mthr && !out.has(t)) out.set(t, { t, best: Math.min(1, 0.35 + sc * 6), kind: 'motion' });
    return [...out.values()].sort((a, b) => a.t - b.t);
  }

  // 前後の余白を付けて区間にし、近い区間を結合。{s, e, best, bestT}
  function build(det, p, roi) {
    const segs = [];
    for (const h of hits(det, p, roi)) {
      const s = Math.max(0, h.t - p.padb), e = Math.min(det.duration, h.t + det.interval + p.pada);
      const last = segs[segs.length - 1];
      if (last && s - last.e <= p.gap) { last.e = Math.max(last.e, e); if (h.best > last.best) { last.best = h.best; last.bestT = h.t; } }
      else segs.push({ s, e, best: h.best, bestT: h.t });
    }
    return segs.filter(x => x.e - x.s >= p.minseg);
  }

  // 手動の調整(0.9.73)を自動の区間に当てる。trim_people.edit_segments と同じ計算(同じ順番)。
  // edits = {add: [[s, e]...](この時間も残す), cut: [[s, e]...](消す), off: [[s, e]...](重なる区間は書き出さない)}
  // 戻り値: [{s, e, best, bestT, off}]。best は重なる自動の区間のいちばん強いもの(手で足しただけの所は 0)
  function edit(segs, edits, duration) {
    const E = edits || {};
    const items = segs.map(g => ({ s: g.s, e: g.e, best: g.best, bestT: g.bestT }))
      .concat((E.add || []).map(([s, e]) => ({ s: Math.max(0, s), e: Math.min(duration, e), best: 0, bestT: null })));
    items.sort((a, b) => a.s - b.s || a.e - b.e);
    let merged = [];
    for (const it of items) {
      if (it.e <= it.s) continue;
      const last = merged[merged.length - 1];
      if (last && it.s <= last.e + 0.001) {   // 丸めの誤差(15.010000000000002 と 15.01)でも接する(trim_people.EDIT_EPS と同じ)
        last.e = Math.max(last.e, it.e); if (it.best > last.best) { last.best = it.best; last.bestT = it.bestT; }
      }
      else merged.push({ ...it });
    }
    for (const [cs, ce] of E.cut || []) {
      const nxt = [];
      for (const g of merged) {
        if (ce <= g.s || cs >= g.e) { nxt.push(g); continue; }
        if (cs > g.s) nxt.push({ ...g, e: cs });
        if (ce < g.e) nxt.push({ ...g, s: ce });
      }
      merged = nxt;
    }
    const off = E.off || [];
    return merged.filter(g => g.e - g.s >= 0.05).map(g => ({ ...g, off: off.some(([os, oe]) => os < g.e && oe > g.s) }));
  }

  root.TPSeg = { edit, CLASS_CAT, CLASS_NAME, setClassOff, boxCat, confFor, inPoly, inRoi, inIgnore, boxOk, iou, stillSet, hits, build };
})(typeof window !== 'undefined' ? window : this);
