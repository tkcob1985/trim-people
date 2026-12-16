// 監視カメラデータ削減  Copyright (C) 2026 karry(tkcob)
// SPDX-License-Identifier: AGPL-3.0-or-later  (全文は LICENSE。このプログラムは無保証です)
// チュートリアル(本番画面)。画面の各部分を順に明るく照らして説明する。
// 上部の「🎓 チュートリアル」、マニュアルのボタン、/?tour=1 で始まる。初めて開いたときは始めるか聞く。
// 手順を足すときは STEPS に { sel: 照らす場所, title, text } を足す(sel が無い・見えないときは中央に出す)。
(function () {
  const STEPS = [
    { title: 'ようこそ', text: '監視カメラの録画から、人が写っていない場面を自動で取り除くツールです。画面の各部分を順に案内します(1〜2 分)。「次へ」で進み、Esc でいつでも終われます。この案内が自動で出るのは最初の 1 回だけです(あとから上の「🎓 チュートリアル」で開けます)。' },
    { sel: 'header .dirs', title: '① 動画フォルダ', text: '録画が入っている動画フォルダと、書き出した動画の保存先(出力フォルダ)を開くボタンです。ボタンの中のバーはそのドライブの空き容量で、緑が空き・赤が使用中です(カーソルを合わせると場所と残りの量)。フォルダは画面上部の「⚙️ 詳細設定」の「フォルダ」の欄で選びます(サブフォルダの中も対象)。' },
    { sel: '#tree', title: '② 動画の一覧', text: '動画を選ぶと中央に表示されます。チェックを付けて「選択を解析予約」、フォルダの「解析」「書き出し」「破損」でまとめて予約できます。「未解析」「未チェック」でまだの動画だけを選べます。動画のアイコンの色は破損チェックの結果(赤 = 壊れた箇所あり、水色 = なし)です。' },
    { sel: '.presetbox', title: '③ おまかせ設定', text: '迷ったら「✨ おまかせ(屋内)」か「✨ おまかせ(屋外)」を押してください。おすすめの値になります。設定には名前を付けて保存もできます。' },
    { sel: '#analyzeBtn', title: '④ 解析する', text: 'AI が録画を調べ、人が写っている時間を記録します。処理は左下の「処理キュー」に並び、残り時間も表示されます。' },
    { sel: '.player', title: '⑤ プレイヤー', text: '見つけた人を枠で囲んで表示します。「削減後をプレビュー」にチェックすると、残す場面だけを続けて再生します。動画のすぐ下のボタンで、再生・一時停止(スペースキーでも)・先頭へ・10 秒 / 30 秒の前後移動・音声のオン / オフ、「再生速度」のボタンで 0.25〜16 倍にできます(キーボードの [ ] でも)。' },
    { sel: '.tl-wrap', title: '⑥ タイムライン', text: '緑が残す場面、白い棒が人を見つけた位置です。ホイールで拡大・縮小、ドラッグで移動、カーソルを合わせるとその時刻の絵が出ます。' },
    { sel: '#dmgBox', title: '⑦ 破損・コマの速さのチェック', text: '録画の壊れた箇所(再生が止まる・絵が崩れる原因)を数秒で調べてタイムラインに赤紫の斜線で示し、コマの速さ(夜や動きが少ないときに落とすカメラがある)をタイムラインの下のバーに色分けで示します。プレビューは壊れた箇所を自動で飛ばします。' },
    { sel: '.zone.inst', title: '⑧ すぐ反映する調整', text: '緑の枠の設定は、解析し直さずにすぐ結果が変わります。しきい値を上げると間違いが減り、下げると見逃しが減ります。「範囲を描く」で、映像の一部だけを見ることもできます(固定カメラ向け)。各項目の「?」で説明が出ます。' },
    { sel: '#revTitle', title: '⑨ 削除される部分の確認', text: '「削除される部分を一覧で見る」で、消える部分を絵で確かめられます。人を見つけたのに基準に届かなかった所は「要確認」として先に並びます。残したいコマは「＋ ここを残す」で残す区間に足せます(「残す区間」の見出しの「＋ 残す区間を追加」でも、始まりと終わりを決めて足せます)。' },
    { sel: '#exportBtn', title: '⑩ 書き出す', text: '残す場面だけをつないだ動画を作ります。「高速モード」にチェックを入れると、画質を落とさず、とても速く書き出します(おすすめ)。' },
    { sel: 'label.mh-cc', title: '⑪ 連結書き出し', text: '何本かの動画をつなげて 1 本に書き出すときは、ここにチェックを入れ、つなげたい順に動画にチェックを付けます(番号が付き、中央の一覧で並べ替えられます。解析済みで、最初の動画と、ファイル名の先頭・形式が同じ動画だけ選べます。条件は変えられます)。中央の「連結して書き出す」で、人のいる場面だけをつないだ 1 本を出力フォルダに「連結_最初の動画の名前.mp4」として作ります。大きすぎるときは「1 ファイルの大きさの上限」で分けて書き出します。処理キューが空のときに使えます。' },
    { sel: '.workers', title: '⑫ 処理キュー', text: '予約した処理の順番待ちです。「⏸ 一時停止」で全体を止め、「▶ 再開」で続きから処理できます。同時に処理する本数を増やすと一括処理が速くなります。「すべて終わったら知らせる」をオンにすると、終わったときに音で知らせます。' },
    { sel: '#autoLine', title: '⑬ 自動処理', text: '「自動処理の設定」でオンにすると、動画フォルダに増えた録画を見つけて自動で解析(または書き出しまで)の予約に入れます。毎日決まった時刻にまとめて処理することもできます。' },
    { sel: '#healthBtn', title: '⑭ 困ったとき', text: '「環境チェック」で必要な部品がそろっているかと、自動テスト(正しく動くか)を確かめられます。エラーが出たら「📋 ログ」の記録をコピーして GitHub の Issues に貼り付けてください。詳しい使い方は「📖 マニュアル」へ。このチュートリアルは「🎓 チュートリアル」でいつでも見られます。' },
  ];
  let i = -1, ui = null;

  function build() {
    ui = document.createElement('div');
    ui.className = 'tour';
    ui.innerHTML = `<div class="tour-block"></div><div class="tour-hole"></div>
      <div class="tour-card" role="dialog" aria-live="polite"><div class="tour-n"></div><b class="tour-t"></b><p class="tour-x"></p>
      <div class="tour-btns"><button type="button" class="tour-skip">終わる</button><span style="flex:1"></span>
      <button type="button" class="tour-prev">戻る</button><button type="button" class="tour-next">次へ</button></div></div>`;
    document.body.appendChild(ui);
    ui.querySelector('.tour-skip').onclick = end;
    ui.querySelector('.tour-prev').onclick = () => go(i - 1);
    ui.querySelector('.tour-next').onclick = () => (i >= STEPS.length - 1 ? end() : go(i + 1));
  }
  const visible = el => el && el.getClientRects().length && el.offsetWidth > 0 && el.offsetHeight > 0 && !el.closest('[hidden]');

  function place() {
    if (!ui || i < 0) return;
    const s = STEPS[i], el = s.sel && document.querySelector(s.sel), hole = ui.querySelector('.tour-hole'), card = ui.querySelector('.tour-card');
    const cw = Math.min(360, innerWidth - 24);
    card.style.width = cw + 'px';
    if (!visible(el)) {         // 照らす場所が無い(動画を選んでいない等)→ 画面の中央に
      hole.style.cssText = 'left:50%;top:50%;width:0;height:0';
      card.style.left = (innerWidth - cw) / 2 + 'px';
      card.style.top = Math.max(12, (innerHeight - card.offsetHeight) / 2) + 'px';
      return;
    }
    const r = el.getBoundingClientRect(), pad = 6;
    const top = Math.max(4, r.top - pad), left = Math.max(4, r.left - pad);
    const w = Math.min(innerWidth - 8, r.width + pad * 2), h = Math.min(innerHeight - 8, r.height + pad * 2);
    hole.style.cssText = `left:${left}px;top:${top}px;width:${w}px;height:${h}px`;
    // カードは照らした場所の下、入らなければ上、それも無理なら右か左
    const ch = card.offsetHeight;
    if (h > innerHeight * 0.6) {     // 大きな場所(右パネルの枠など)は、右下の隅にカードを出す
      card.style.left = (innerWidth - cw - 16) + 'px'; card.style.top = (innerHeight - ch - 16) + 'px'; return;
    }
    let y = top + h + 10, x = Math.min(innerWidth - cw - 12, Math.max(12, left));
    if (y + ch > innerHeight - 12) y = top - ch - 10;
    if (y < 12) { y = Math.max(12, Math.min(innerHeight - ch - 12, top));
      x = left + w + 12 + cw < innerWidth ? left + w + 12 : Math.max(12, left - cw - 12); }
    card.style.left = x + 'px'; card.style.top = y + 'px';
  }

  function go(n) {
    if (n < 0 || n >= STEPS.length) return;
    i = n;
    const s = STEPS[i], el = s.sel && document.querySelector(s.sel);
    ui.querySelector('.tour-n').textContent = `${i + 1} / ${STEPS.length}`;
    ui.querySelector('.tour-t').textContent = s.title;
    ui.querySelector('.tour-x').textContent = s.text + (s.sel && !visible(el) ? '(動画を選ぶと、この部分が表示されます)' : '');
    ui.querySelector('.tour-prev').disabled = i === 0;
    ui.querySelector('.tour-next').textContent = i === STEPS.length - 1 ? '終わる' : i === 0 ? '始める' : '次へ';
    if (visible(el)) el.scrollIntoView({ block: 'center', behavior: 'instant' in document.documentElement.style ? 'instant' : 'auto' });
    place();
    setTimeout(place, 120);
    ui.querySelector('.tour-next').focus();
  }

  function start() {
    try { localStorage.setItem('tp_tourSeen', 'true'); } catch (e) {}
    // この PC で出したことをツールにも覚える(ブラウザやアドレスが変わっても、もう出さない。0.9.48)
    fetch('/api/tour_seen', { method: 'POST', headers: { 'X-TP': '1' } }).catch(() => {});
    // 動画を選んでいなければ、一覧の最初の動画を選んで見せる(表示するだけ。解析はしない)
    // (本番画面の state・select は別のスクリプトの const / 関数なので、名前で参照する)
    try {
      if (typeof state !== 'undefined' && !state.cur && typeof select === 'function') {
        const first = Object.keys(state.files || {}).sort()[0];
        if (first) select(first);
      }
    } catch (e) {}
    if (!ui) build();
    ui.hidden = false;
    go(0);
  }
  function end() { if (ui) ui.hidden = true; i = -1; }

  document.addEventListener('keydown', e => {
    if (!ui || ui.hidden) return;
    if (e.key === 'Escape') end();
    else if (e.key === 'ArrowRight') ui.querySelector('.tour-next').click();
    else if (e.key === 'ArrowLeft' && i > 0) go(i - 1);
  });
  addEventListener('resize', place);
  addEventListener('scroll', place, true);

  window.TPTour = { start, end, STEPS };
  // /?tour=1 で開かれた(マニュアルから)、または初めて開いた → 始める
  addEventListener('load', async () => {
    if (window.termsReady) await window.termsReady;   // 利用規約に同意してから(0.9.49)
    let seen = false;
    try { seen = localStorage.getItem('tp_tourSeen') === 'true'; } catch (e) { seen = true; }
    if (new URLSearchParams(location.search).get('tour') === '1') {
      history.replaceState(null, '', location.pathname);
      setTimeout(start, 600);
      return;
    }
    if (seen) return;
    // このブラウザでは初めてでも、この PC で一度出していれば出さない(ツールが覚えている。0.9.48)
    try { if ((await (await fetch('/api/config')).json()).tour_seen) { localStorage.setItem('tp_tourSeen', 'true'); return; } } catch (e) {}
    setTimeout(start, 1200);   // 最初のカード(ようこそ)で「終わる」も選べる
  });
})();
