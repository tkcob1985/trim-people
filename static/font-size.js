// 監視カメラデータ削減  Copyright (C) 2026 karry(tkcob)
// SPDX-License-Identifier: AGPL-3.0-or-later  (全文は LICENSE。このプログラムは無保証です)
// 文字の大きさ(小・中・大。0.9.201、ユーザー指定 2026-12-15)。各画面の <head> の最初で読み、描く前に倍率を決める。
// 各画面の CSS の文字の大きさは calc(13px * var(--fs, 1)) の形で書いてあり、--fs を変えると文字だけが大きさを変える
// (ボタン・枠・映像・タイムラインの大きさは変えない)。このブラウザの localStorage(tp_fs)に覚え、
// 開いているほかの画面(比較画面・マニュアルなど)にもすぐ効かせる。既定は「中」(1 倍 = 0.9.200 までと同じ)
(() => {
  const SCALE = { small: 0.9, medium: 1, large: 1.15 };
  const root = document.documentElement;
  const read = () => { try { const v = localStorage.getItem('tp_fs'); return SCALE[v] ? v : 'medium'; } catch { return 'medium'; } };
  const apply = v => {
    if (!SCALE[v]) v = 'medium';
    root.style.setProperty('--fs', String(SCALE[v])); root.dataset.fs = v;
    window.dispatchEvent(new CustomEvent('tp-fontsize', { detail: v }));
    return v;
  };
  apply(read());
  window.tpFontSize = {
    SCALE, get: read,
    set(v) { if (!SCALE[v]) v = 'medium'; try { localStorage.setItem('tp_fs', v); } catch {} return apply(v); },   // 覚えてから知らせる
  };
  window.addEventListener('storage', e => { if (e.key === 'tp_fs') apply(read()); });
})();
