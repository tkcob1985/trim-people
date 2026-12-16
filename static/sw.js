// 監視カメラデータ削減  Copyright (C) 2026 karry(tkcob)
// SPDX-License-Identifier: AGPL-3.0-or-later  (全文は LICENSE。このプログラムは無保証です)
// サーバーが止まっていても画面を出すための Service Worker(/sw.js として配信)。
// 画面(/ と /compare)と /static/ のファイルは「まずサーバーから取り、取れたら保存。
// 取れなければ保存しておいたものを出す」(ネットワーク優先)。API や動画はそのまま通す。
// 画面側は API が失敗すると「サーバー停止中」と起動のしかたを表示する。
const CACHE = 'tp-shell-v1';

// 登録した時点で画面を保存しておく(初めて開いた直後にサーバーが止まっても出せるように)
self.addEventListener('install', e => e.waitUntil(
  caches.open(CACHE).then(c => c.addAll(['/', '/static/timeline-zoom.js', '/static/video-guard.js', '/static/segments.js', '/static/help.js', '/static/tour.js', '/static/font-size.js', '/static/theme.js', '/manual'])).catch(() => {}).then(() => self.skipWaiting())));
self.addEventListener('activate', e => e.waitUntil(self.clients.claim()));

self.addEventListener('fetch', e => {
  const req = e.request, u = new URL(req.url);
  if (req.method !== 'GET' || u.origin !== location.origin) return;
  const shell = req.mode === 'navigate' || u.pathname.startsWith('/static/');
  if (!shell) return;
  e.respondWith(
    fetch(req).then(r => {
      if (r.ok) { const copy = r.clone(); caches.open(CACHE).then(c => c.put(req, copy)); }
      return r;
    }).catch(async () => {
      const c = await caches.open(CACHE);
      return (await c.match(req, { ignoreSearch: true })) || (await c.match('/')) ||
        new Response('サーバーが停止しています。ツールのフォルダの中の Windows フォルダの start.bat(Mac は Mac フォルダの start.command)を実行してください。',
                     { status: 503, headers: { 'Content-Type': 'text/plain; charset=utf-8' } });
    })
  );
});
