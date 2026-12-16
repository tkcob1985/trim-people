// 監視カメラデータ削減  Copyright (C) 2026 karry(tkcob)
// SPDX-License-Identifier: AGPL-3.0-or-later  (全文は LICENSE。このプログラムは無保証です)
// 画面の明るさ(自動 / 明るい / 暗い)。0.9.194 で本番画面だけに作り、0.9.202 でどの画面(比較画面・マニュアル・
// 変更履歴・利用規約)にも効くよう共通の部品にした(ユーザー指定)。各画面の </style> の直後で読み、描く前に当てる。
// ダークモードの規則(@media (prefers-color-scheme: dark))の条件を書き換えて、PC の設定によらず暗い / 明るい画面にする。
// このブラウザの localStorage(tp_theme)に覚え、開いているほかの画面にもすぐ効かせる(storage イベント)
(() => {
  const MODES = ['auto', 'light', 'dark'];
  const root = document.documentElement;
  const read = () => {
    try { const v = localStorage.getItem('tp_theme') || localStorage.getItem('tp_theme_test'); return MODES.includes(v) ? v : 'auto'; }
    catch { return 'auto'; }
  };
  let scheme = null;   // その画面がもともと color-scheme(スクロールバーなどの色)を指定しているか
  const apply = mode => {
    if (!MODES.includes(mode)) mode = 'auto';
    for (const sh of document.styleSheets) {
      let rules; try { rules = sh.cssRules; } catch { continue; }
      for (const r of rules) if (r instanceof CSSMediaRule) {
        if (r._tpMedia === undefined) { if (!/prefers-color-scheme:\s*dark/.test(r.media.mediaText)) continue; r._tpMedia = r.media.mediaText; }
        r.media.mediaText = mode === 'dark' ? 'all' : mode === 'light' ? 'not all' : r._tpMedia;
      }
    }
    if (scheme === null) scheme = getComputedStyle(root).colorScheme || 'normal';
    if (scheme !== 'normal') root.style.colorScheme = mode === 'auto' ? '' : mode;
    root.dataset.theme = mode;
    window.dispatchEvent(new CustomEvent('tp-theme', { detail: mode }));
    return mode;
  };
  // 暗い画面かどうか(canvas の色を決める所など。PC の設定と選んだ明るさの両方を見る)
  const isDark = () => { const m = read(); return m === 'auto' ? matchMedia('(prefers-color-scheme: dark)').matches : m === 'dark'; };
  apply(read());
  window.tpTheme = {
    get: read, isDark,
    set(v) {
      if (!MODES.includes(v)) v = 'auto';
      try { localStorage.setItem('tp_theme', v); localStorage.removeItem('tp_theme_test'); } catch {}
      return apply(v);
    },
  };
  window.addEventListener('storage', e => { if (e.key === 'tp_theme') apply(read()); });
})();
