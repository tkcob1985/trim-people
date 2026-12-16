// 監視カメラデータ削減  Copyright (C) 2026 karry(tkcob)
// SPDX-License-Identifier: AGPL-3.0-or-later  (全文は LICENSE。このプログラムは無保証です)
// 時間軸の拡大・移動。本番画面と比較画面で共用。
//   ホイール / トラックパッドのピンチ: マウス位置を中心に拡大・縮小
//   横スクロール / Shift+ホイール / ドラッグ: 左右に移動
//   クリック(動かさずに離す): onClick(時刻) を呼ぶ
(function () {
  const fmtT = t => {
    t = Math.max(0, t);
    const h = Math.floor(t / 3600), m = Math.floor(t % 3600 / 60), s = Math.floor(t % 60);
    return (h ? h + ':' + String(m).padStart(2, '0') : m) + ':' + String(s).padStart(2, '0');
  };

  class TimeView {
    constructor(getDuration, onChange) {
      this.getDuration = getDuration;
      this.onChange = onChange;
      this.start = 0; this.end = 0; this.dur = 0;
      this.minSpan = 3;          // これ以上は拡大しない(秒)
      // 手動で拡大・移動した後は自動追従を止める(再生位置が表示範囲に戻ったら再開)
      this.manual = false;
    }
    // 動画が変わったら全体表示に戻す。毎フレーム呼んでよい
    sync() {
      const d = this.getDuration() || 0;
      if (Math.abs(d - this.dur) > 1e-6) { this.dur = d; this.start = 0; this.end = d; this.manual = false; this.onChange && this.onChange(); }
      return d;
    }
    get span() { return Math.max(1e-6, this.end - this.start); }
    get zoom() { return this.dur ? this.dur / this.span : 1; }
    x(t, w) { return (t - this.start) / this.span * w; }
    t(x, w) { return this.start + x / w * this.span; }
    set(start, end) {
      this.sync();
      const d = this.dur; if (!d) return;
      const span = Math.min(d, Math.max(Math.min(this.minSpan, d), end - start));
      start = Math.max(0, Math.min(d - span, start));
      if (Math.abs(start - this.start) < 1e-9 && Math.abs(start + span - this.end) < 1e-9) return;
      this.start = start; this.end = start + span;
      this.onChange && this.onChange();
    }
    zoomAt(t, factor) {
      const s = this.span / factor, r = (t - this.start) / this.span;
      this.set(t - r * s, t - r * s + s);
    }
    zoomCenter(factor) { this.zoomAt(this.start + this.span / 2, factor); }
    pan(dt) { this.set(this.start + dt, this.end + dt); }
    reset() { this.manual = false; this.set(0, this.dur); }
    // 表示範囲の外なら、その時刻が見えるように移動(区間へのジャンプなど。自動追従も再開)
    reveal(t) { this.manual = false; if (t < this.start || t > this.end) this.set(t - this.span * 0.2, t + this.span * 0.8); }
    // 再生位置を表示して自動追従を再開
    goTo(t) { this.manual = false; this.set(t - this.span * 0.1, t + this.span * 0.9); }
    inView(t) { return t >= this.start && t <= this.end; }
    // 再生中は再生位置が画面外に出たら追いかける。ただし手動で動かした後は、
    // 再生位置が表示範囲に戻ってくるまで追いかけない
    follow(t) {
      if (this.manual) { if (this.inView(t)) this.manual = false; return; }
      if (this.zoom > 1.01 && (t > this.end || t < this.start - 0.5)) this.set(t - this.span * 0.1, t + this.span * 0.9);
    }

    attach(cv, onClick) {
      cv.addEventListener('wheel', e => {
        if (!this.sync()) return;
        e.preventDefault();
        const r = cv.getBoundingClientRect();
        const unit = e.deltaMode === 1 ? 33 : e.deltaMode === 2 ? r.width : 1;
        const dx = (e.shiftKey ? e.deltaY : e.deltaX) * unit, dy = e.shiftKey ? 0 : e.deltaY * unit;
        this.manual = true;
        if (Math.abs(dx) > Math.abs(dy)) { this.pan(dx / r.width * this.span); return; }
        this.zoomAt(this.t(e.clientX - r.left, r.width), Math.pow(1.002, -dy));
      }, { passive: false });
      let down = null;
      cv.addEventListener('pointerdown', e => {
        if (e.button !== 0) return;
        this.sync();
        down = { x: e.clientX, start: this.start, moved: false };
        try { cv.setPointerCapture(e.pointerId); } catch (_) {}
      });
      cv.addEventListener('pointermove', e => {
        if (!down) return;
        const dx = e.clientX - down.x;
        if (Math.abs(dx) > 4) down.moved = true;
        if (down.moved && this.zoom > 1.001) {
          this.manual = true;
          const r = cv.getBoundingClientRect(), s = down.start - dx / r.width * this.span;
          this.set(s, s + this.span);
          cv.style.cursor = 'grabbing';
        }
      });
      const up = e => {
        if (down && !down.moved && e.type === 'pointerup') {
          const r = cv.getBoundingClientRect();
          onClick && onClick(this.t(e.clientX - r.left, r.width));
        }
        down = null; cv.style.cursor = '';
      };
      cv.addEventListener('pointerup', up);
      cv.addEventListener('pointercancel', up);
    }

    // 目盛り(時刻)を描く
    drawTicks(c, w, h, color) {
      const steps = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 14400];
      const step = steps.find(s => s / this.span * w >= 64) || 14400;
      c.save();
      c.fillStyle = color; c.font = '10px -apple-system, sans-serif'; c.textBaseline = 'top'; c.globalAlpha = .75;
      for (let t = Math.ceil(this.start / step) * step; t <= this.end + 1e-6; t += step) {
        const x = Math.round(this.x(t, w));
        c.fillRect(x, 0, 1, 6);
        c.fillText(fmtT(t), x + 3, 1);
      }
      c.restore();
    }
  }

  // 拡大ボタン・表示範囲・全体図(ミニマップ)
  function mountZoomUI(view, bar, overview, getMarks, css) {
    bar.innerHTML = `<button class="sm" data-z="out" title="縮小">−</button><button class="sm" data-z="in" title="拡大">＋</button>
      <button class="sm" data-z="all" title="全体を表示">全体</button>
      <button class="sm" data-z="play" title="再生位置を表示して、再生に合わせた自動追従を再開">▶ 再生位置へ</button><span class="zinfo"></span>
      <span class="zhint">ホイールで拡大・縮小、ドラッグや横スクロールで移動</span>`;
    let lastPlayT = 0;
    bar.querySelector('[data-z=in]').onclick = () => { view.manual = true; view.zoomCenter(2); };
    bar.querySelector('[data-z=out]').onclick = () => { view.manual = true; view.zoomCenter(0.5); };
    bar.querySelector('[data-z=play]').onclick = () => view.goTo(lastPlayT);
    bar.querySelector('[data-z=all]').onclick = () => view.reset();
    const info = bar.querySelector('.zinfo');
    // 全体図: クリック/ドラッグでその位置を中心に表示
    let drag = false;
    const go = e => {
      const r = overview.getBoundingClientRect(), t = (e.clientX - r.left) / r.width * view.dur;
      view.manual = true;
      view.set(t - view.span / 2, t + view.span / 2);
    };
    overview.addEventListener('pointerdown', e => { drag = true; try { overview.setPointerCapture(e.pointerId); } catch (_) {} go(e); });
    overview.addEventListener('pointermove', e => { if (drag) go(e); });
    overview.addEventListener('pointerup', () => { drag = false; });
    let lastInfo = '';
    return function paint(playT) {
      const zoomed = view.zoom > 1.01;
      if (playT != null) lastPlayT = playT;
      // 再生位置が表示範囲の外にあるときだけ「再生位置へ」を出す
      bar.querySelector('[data-z=play]').hidden = !(zoomed && playT != null && !view.inView(playT));
      const txt = !view.dur ? '' : zoomed
        ? `×${view.zoom < 10 ? view.zoom.toFixed(1) : Math.round(view.zoom)} 表示中 ${fmtT(view.start)} – ${fmtT(view.end)}`
        : '全体を表示中';
      if (txt !== lastInfo) { info.textContent = txt; lastInfo = txt; }
      bar.querySelector('[data-z=all]').disabled = !zoomed;
      bar.querySelector('[data-z=out]').disabled = !zoomed;
      overview.style.display = zoomed ? 'block' : 'none';
      if (!zoomed) return;
      const dpr = devicePixelRatio || 1, w = overview.clientWidth, h = overview.clientHeight;
      if (!w) return;
      if (overview.width !== w * dpr) { overview.width = w * dpr; overview.height = h * dpr; }
      const c = overview.getContext('2d'); c.setTransform(dpr, 0, 0, dpr, 0, 0);
      c.fillStyle = css('--cut'); c.fillRect(0, 0, w, h);
      const d = view.dur;
      for (const m of getMarks()) {          // [{s, e, color}]
        c.fillStyle = m.color; c.globalAlpha = .8;
        c.fillRect(m.s / d * w, m.y || 0, Math.max(1, (m.e - m.s) / d * w), m.h || h);
      }
      c.globalAlpha = 1;
      const x0 = view.start / d * w, x1 = view.end / d * w;
      c.fillStyle = 'rgba(127,127,127,.25)'; c.fillRect(x0, 0, Math.max(2, x1 - x0), h);
      c.strokeStyle = css('--text'); c.lineWidth = 1.5; c.strokeRect(x0 + .75, .75, Math.max(2, x1 - x0) - 1.5, h - 1.5);
      if (playT != null) { c.fillStyle = css('--play'); c.fillRect(playT / d * w - 1, 0, 2, h); }
    };
  }

  window.TimeView = TimeView;
  window.mountZoomUI = mountZoomUI;
})();
