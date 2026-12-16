// 監視カメラデータ削減  Copyright (C) 2026 karry(tkcob)
// SPDX-License-Identifier: AGPL-3.0-or-later  (全文は LICENSE。このプログラムは無保証です)
// 画面のスクリプトのエラーをサーバーのログ(画面上部の「📋 ログ」)に書く(0.9.140)。
// ログをオフにしているときは、サーバーが何も書かない。送り先はこの PC のサーバー(localhost)だけ
(() => {
  const page = location.pathname.split('/').pop() || 'index';
  let n = 0;
  const send = (msg, src, line, col, stack) => {
    if (++n > 30) return;   // 同じエラーが繰り返すときに送り続けない
    try {
      fetch('/api/log/client', { method: 'POST', headers: { 'Content-Type': 'application/json', 'X-TP': '1' },
        body: JSON.stringify({ msg: String(msg || ''), src: String(src || '').split('/').pop(), line, col,
                               stack: stack ? String(stack).slice(0, 2000) : '', page }) }).catch(() => {});
    } catch {}
  };
  window.addEventListener('error', e => {
    if (/ResizeObserver loop/.test(e.message || '')) return;   // ブラウザが出す害のない知らせ(動作に影響しない)
    if (e.error || e.message) send(e.message, e.filename, e.lineno, e.colno, e.error && e.error.stack);
  });
  window.addEventListener('unhandledrejection', e => {
    const r = e.reason; send('(Promise)' + (r && r.message || r), '', '', '', r && r.stack);
  });
})();
