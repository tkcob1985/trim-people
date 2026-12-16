// 監視カメラデータ削減  Copyright (C) 2026 karry(tkcob)
// SPDX-License-Identifier: AGPL-3.0-or-later  (全文は LICENSE。このプログラムは無保証です)
// 壊れた録画の再生対策(本番画面・比較画面の共通部品)。
// 監視カメラの録画には壊れたフレームが混じることがあり、ブラウザによって次のように止まる:
//   - Chrome / Edge / Claude アプリ(Mac の VideoToolbox で解読): 解読エラー(MEDIA_ERR_DECODE、
//     VTDecompressionOutputCallback -12909)で再生が止まり、そのあとは位置を動かしても動かない
//   - Safari など: 時間は進むのに絵が止まる(位置を動かすとまた動き出す)
// どちらも、壊れた箇所の少し先へ移れば続きを再生できる(読み込み直しが要るのは前者)。
// guardVideo(video, { onSkip }) で、自動で少し先へ飛ばして再生を続ける。
// 飛ばす幅は 1 秒から。同じ所で続けて止まるたびに 1 秒ずつ広げる(最大 8 秒)。
(function () {
  const STEP0 = 1.0, STEP_MAX = 8.0;

  function guardVideo(v, opts = {}) {
    let step = STEP0, lastFail = -1e9, reloading = false, chainFrom = -1e9;
    let lastFrame = performance.now(), lastFrameCT = 0;

    const next = t => {
      // 前回の失敗のすぐ先でまた止まった = 壊れた範囲がまだ続いている → 飛ばす幅を広げる
      const cont = t >= lastFail - 0.2 && t <= lastFail + step + 1.0;
      step = cont ? Math.min(step + 1.0, STEP_MAX) : STEP0;
      if (!cont) chainFrom = t;          // 壊れた範囲の始まり(最後まで壊れていたときの知らせに使う)
      lastFail = t;
      return t + step;
    };
    const report = (from, to) => { try { opts.onSkip && opts.onSkip(from, to); } catch (e) { console.error(e); } };

    // 読み込み直している間は動画の絵が消えて(黒く)ちらつくので、直前の絵を poster として見せておく。
    // そのため、再生中の絵を小さな画像に時々(0.3 秒ごと)写しておく
    const snap = document.createElement('canvas');
    let snapAt = 0, snapOk = false;
    const takeSnap = () => {
      const now = performance.now();
      if (now - snapAt < 300 || !v.videoWidth || v.readyState < 2) return;
      snapAt = now;
      try {
        snap.width = 480; snap.height = Math.max(1, Math.round(480 * v.videoHeight / v.videoWidth));
        snap.getContext('2d').drawImage(v, 0, 0, snap.width, snap.height);
        snapOk = true;
      } catch (e) { snapOk = false; }
    };
    const clearPoster = () => { if (v.dataset.guardPoster) { v.removeAttribute('poster'); delete v.dataset.guardPoster; } };
    v.addEventListener('playing', clearPoster);
    v.addEventListener('seeked', () => { if (v.readyState >= 2) clearPoster(); });
    // 破損チェック済みの壊れた箇所(video.guardSpots)のうち、t を含むもの
    const spotAt = (t, ahead = 0) => (v.guardSpots || []).find(([a, b]) => t >= a - ahead && t < b);

    // 1) 解読エラー: 同じ動画を読み込み直して、壊れた箇所の先から続ける
    v.addEventListener('error', () => {
      const err = v.error;
      if (!err || err.code !== err.MEDIA_ERR_DECODE || reloading) return;
      const src = v.currentSrc || v.src;
      if (!src) return;
      // 壊れた箇所が分かっていれば、その終わりまで一度に飛ぶ(1 秒ずつ試すと何度も読み込み直してちらつく)
      const known = spotAt(v.currentTime, 1.0);
      const from = v.currentTime, to = known && !(isFinite(v.duration) && known[1] >= v.duration - 0.5) ? known[1] + 0.05 : next(from);
      const dur = v.duration;
      if (isFinite(dur) && to >= dur) { report(Math.min(from, chainFrom), null); return; }
      const rate = v.playbackRate, wasPlaying = true;   // 再生中に起きる(一時停止中は解読しない)
      reloading = true;
      if (snapOk) { try { v.poster = snap.toDataURL('image/jpeg', 0.8); v.dataset.guardPoster = '1'; } catch (e) {} }
      v.addEventListener('loadedmetadata', () => {
        v.currentTime = to;
        v.playbackRate = rate;
        if (wasPlaying) v.play().catch(() => {});
        reloading = false;
      }, { once: true });
      v.src = src;
      v.load();
      report(from, to);
    });

    // 0) 破損チェック済み(video.guardSpots = [[開始, 終了], ...])なら、壊れた箇所に入る前に飛ばす
    //    (止まってから読み込み直すより速く、途切れが短い)。解読は表示より少し先を進むので、速く再生するほど
    //    手前で飛ばす(0.3 秒 + 再生速度 × 0.25 秒。timeupdate は約 0.25 秒ごとにしか来ず、4 倍・16 倍では
    //    間に合わずに解読エラー → 読み込み直し(ちらつき)になっていたので、表示するコマごとにも確かめる)
    const preSkip = () => {
      const spots = v.guardSpots;
      if (!spots || !spots.length || v.paused || v.seeking || reloading) return;
      const t = v.currentTime, g = spotAt(t, 0.3 + 0.25 * Math.max(1, v.playbackRate));
      if (!g) return;
      // 動画の終わりまで壊れている(途中から 0 で埋まっている・途中で切れている など): そこで止めて知らせる
      if (isFinite(v.duration) && g[1] >= v.duration - 0.5) { v.pause(); report(g[0], null); return; }
      v.currentTime = g[1] + 0.05;
      report(g[0], g[1] + 0.05);
    };
    v.addEventListener('timeupdate', preSkip);

    // 2) 時間は進むのに絵が出ない: 少し先へ移る(移ると解読をやり直して動き出す)
    if ('requestVideoFrameCallback' in HTMLVideoElement.prototype) {
      const onFrame = () => { lastFrame = performance.now(); lastFrameCT = v.currentTime; takeSnap(); preSkip(); v.requestVideoFrameCallback(onFrame); };
      v.requestVideoFrameCallback(onFrame);
      v.addEventListener('seeked', () => { lastFrame = performance.now(); lastFrameCT = v.currentTime; });
      v.addEventListener('play', () => { lastFrame = performance.now(); lastFrameCT = v.currentTime; });
      setInterval(() => {
        if (v.paused || v.seeking || reloading || document.hidden || v.readyState < 3 || v.error) return;
        // 画面に絵が届かないまま、再生位置だけが 2 秒(再生速度ぶん)以上進んだ
        const idle = performance.now() - lastFrame, adv = v.currentTime - lastFrameCT;
        if (idle > 2000 && adv > 1.5 * Math.max(1, v.playbackRate)) {
          const from = lastFrameCT, to = next(v.currentTime);
          if (isFinite(v.duration) && to >= v.duration) return;
          lastFrame = performance.now(); lastFrameCT = to;
          v.currentTime = to;
          report(from, to);
        }
      }, 500);
    }
  }

  window.guardVideo = guardVideo;
  // 「1:03」の形
  window.fmtGuardTime = t => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, '0')}`;
})();
