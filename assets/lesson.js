/* 各單元講義共用：章節列、填空對答案、紙筆題自評、一次顯示一段。
   沿用 or-course 的 lesson.js，拿掉 LP 專用的圖與單形表，頁面只要寫 HTML 屬性。 */
const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)];
const PAGE = document.body.dataset.page;

if (window.renderMathInElement) renderMathInElement(document.body, { delimiters: [{ left: '$$', right: '$$', display: true }, { left: '\\(', right: '\\)', display: false }], throwOnError: false });
// 公式太寬時先縮小（最小 78%，手機 64%），仍太寬才左右捲
function fit() {
  $$('.katex-display').forEach(d => {
    d.style.fontSize = ''; if (!d.clientWidth) return;
    const r = d.clientWidth / d.scrollWidth; if (r < 1) d.style.fontSize = Math.max(innerWidth < 600 ? .64 : .78, r * .98) + 'em';
    d.classList.toggle('over', d.scrollWidth > d.clientWidth + 1);
  });
}
addEventListener('resize', fit); document.fonts?.ready.then(fit); document.addEventListener('toggle', fit, true);

/* ---------- 紀錄（只存在這台裝置） ---------- */
const KEY = 'ms-lesson-' + PAGE; let S = { t: {}, m: {}, v: {}, at: '', all: false };
try { S = Object.assign(S, JSON.parse(localStorage.getItem(KEY))); } catch {}
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(S)); } catch {} paint(); };

/* ---------- 填空與選擇 ----------
   <input class="in" data-a="答案" data-h="提示">；答案可寫分數 1/3，或用 | 列出幾個都對的寫法 */
const num = x => {
  x = x.trim().replace(/[０-９．／－]/g, c => String.fromCharCode(c.charCodeAt(0) - 65248)).replace(/[,，\s]/g, '').replace('−', '-');
  if (!/^-?[\d.]+(\/-?[\d.]+)?$/.test(x)) return NaN;
  const [a, b] = x.split('/'); return b === undefined ? +a : a / b;
};
const same = (x, a) => Math.abs(num(x) - num(a)) < .006;
const tasks = $$('.task').map((t, i) => {
  const id = (t.closest('[id]')?.id || 't') + '-' + i, ins = $$('.in', t), ops = $$('.op', t), con = t.nextElementSibling?.matches('.concept') ? t.nextElementSibling : null;
  const right = el => {
    if (el.tagName === 'SELECT') return el.value === el.dataset.a;
    if (!el.dataset.a.split('|').some(a => same(el.value, a))) return false;
    return !el.dataset.g || !ins.some(o => o !== el && o.dataset.g === el.dataset.g && num(o.value) === num(el.value));
  };
  const fb = (ok, s) => { const f = $('.fb', t); f.className = 'fb ' + (ok ? 'good' : 'bad'); f.textContent = s; };
  const fill = () => {
    const used = {};
    ins.forEach(el => { const A = el.dataset.a.split('|'), k = el.dataset.g; el.value = k ? A[used[k] = (used[k] ?? -1) + 1] : A[0]; el.classList.remove('bad'); el.classList.add('good'); });
    ops.forEach(o => { o.classList.remove('bad'); if (o.dataset.ok === '1') o.classList.add('good'); });
  };
  const open = () => { if (con) { con.hidden = false; fit(); } };
  const finish = how => { S.t[id] = how; open(); save(); };
  const check = () => {
    ins.forEach(el => { el.classList.toggle('good', right(el)); el.classList.toggle('bad', !right(el)); });
    const bad = ins.filter(el => !right(el));
    if (!bad.length) { fb(1, '全對。' + (con ? '往下看完整寫法和原因。' : '')); finish('ok'); }
    else fb(0, `還有 ${bad.length} 格要改。第一個：${bad[0].dataset.h}`);
  };
  const chk = $('.chk', t); if (chk) { chk.onclick = check; ins.forEach(el => el.addEventListener('keydown', e => { if (e.key === 'Enter') check(); })); }
  ops.forEach(o => o.onclick = () => { const ok = o.dataset.ok === '1'; o.classList.add(ok ? 'good' : 'bad'); fb(ok, o.dataset.h); if (ok) finish('ok'); });
  $('.show', t).onclick = () => { fill(); fb(1, '答案已填上。' + (con ? '往下看完整寫法和原因。' : '')); finish('seen'); };
  if (S.t[id]) { fill(); open(); }
  return { id, el: t };
});

/* ---------- 紙筆題自評：每個 .q[id] 的最後一個 <details> 後面加「我會了／要再練」 ---------- */
const marks = $$('.q[id]').map(q => {
  const d = [...q.children].filter(e => e.tagName === 'DETAILS').pop(), id = q.id; if (!d) return null;
  const bar = document.createElement('div'); bar.className = 'mark';
  bar.innerHTML = '<span>對完答案：</span><button class="y" aria-pressed="false">我會了</button><button class="n" aria-pressed="false">要再練</button>'; d.append(bar);
  const show = () => { const v = S.m[id]; q.classList.toggle('ok', v === 1); q.classList.toggle('redo', v === 0); [['.y', 1], ['.n', 0]].forEach(([s, k]) => { $(s, bar).classList.toggle('on', v === k); $(s, bar).setAttribute('aria-pressed', v === k); }); };
  const set = v => { if (S.m[id] === v) delete S.m[id]; else S.m[id] = v; show(); save(); };
  $('.y', bar).onclick = () => set(1); $('.n', bar).onclick = () => set(0); show();
  return { id, el: q };
}).filter(Boolean);

/* ---------- 位置與進度 ---------- */
const chips = $$('.chips a'), secs = chips.map(a => $(a.getAttribute('href'))); let cur = 0;
const index = (els, y) => { let i = 0; els.forEach((e, j) => { if (e.getBoundingClientRect().top <= y) i = j; }); return i; };
function paint() {
  chips.forEach((a, i) => {
    const t = tasks.filter(x => secs[i].contains(x.el)), m = marks.filter(x => secs[i].contains(x.el));
    const all = t.length + m.length ? t.every(x => S.t[x.id]) && m.every(x => S.m[x.id] === 1) : !!S.v[secs[i].id] && i !== cur;
    a.classList.toggle('cur', i === cur); a.classList.toggle('done', all); a.classList.toggle('redo', m.some(x => S.m[x.id] === 0));
    i === cur ? a.setAttribute('aria-current', 'true') : a.removeAttribute('aria-current');
  });
  const L = $('.todo-list'); if (L) { const r = marks.filter(x => S.m[x.id] === 0); L.innerHTML = r.length ? '<strong>你標記要再練的：</strong>' + r.map(x => `<a href="#${x.id}">${$('.qh', x.el).firstChild.textContent.trim()}</a>`).join('、') : ''; }
  // 首頁用：這一單元做了幾題
  try { localStorage.setItem('ms-stat-' + PAGE, JSON.stringify({ done: tasks.filter(x => S.t[x.id]).length + marks.filter(x => S.m[x.id] === 1).length, total: tasks.length + marks.length, redo: marks.filter(x => S.m[x.id] === 0).length })); } catch {}
}
function spy() {
  if (!S.all) return;
  let i = index(secs, innerHeight * .35); if (scrollY > 50 && scrollY + innerHeight >= document.documentElement.scrollHeight - 2) i = secs.length - 1;
  if (i !== cur) { cur = i; S.v[secs[i].id] = 1; save(); }
}
// 一次顯示一段；「整頁顯示」時全部展開
function show(i, target) {
  cur = i; S.at = secs[i].id; S.v[S.at] = 1; document.body.classList.toggle('paged', !S.all);
  secs.forEach((s, j) => s.classList.toggle('on', j === i)); fit(); save();
  const t = target && target !== secs[i] ? target : S.all ? secs[i] : null;
  if (t) t.scrollIntoView({ behavior: 'instant' }); else if (target) scrollTo({ top: $('main').offsetTop - $('.chips').offsetHeight, behavior: 'instant' });
  spy();
}
function goHash() {
  const e = location.hash.length > 1 && document.getElementById(decodeURIComponent(location.hash.slice(1))), i = e ? secs.findIndex(s => s.contains(e)) : -1;
  if (i >= 0) { const d = e.closest('details'); if (d && e !== d) d.open = true; show(i, e); } return i >= 0;
}
document.addEventListener('click', e => {
  const a = e.target.closest('a[href^="#"]'); if (!a) return; e.preventDefault();
  if (a.getAttribute('href') !== location.hash) history.pushState(0, '', a.getAttribute('href')); goHash();
});
addEventListener('popstate', () => goHash() || show(0));
secs.forEach((s, i) => { if (i < secs.length - 1) { const p = document.createElement('p'); p.className = 'nextsec'; p.innerHTML = `<a href="#${secs[i + 1].id}">下一段：${chips[i + 1].textContent} →</a>`; s.append(p); } });
const allBtn = $('#all'), label = () => { allBtn.textContent = S.all ? '一次一段' : '整頁顯示'; };
allBtn.onclick = () => { S.all = !S.all; label(); show(cur, secs[cur]); }; label();

$('#reset')?.addEventListener('click', () => { if (confirm('清除這一單元所有作答和標記？')) { history.replaceState(0, '', location.pathname); localStorage.removeItem(KEY); localStorage.removeItem('ms-stat-' + PAGE); location.reload(); } });
addEventListener('scroll', spy, { passive: true }); addEventListener('resize', spy);
goHash() || show(Math.max(0, secs.findIndex(s => s.id === S.at)));
// 章節列可以左右滑時，把目前這一段的標籤捲到看得見的地方
const keepChip = () => { const a = $('.chips a.cur'); if (a && $('.chips').scrollWidth > $('.chips').clientWidth) a.scrollIntoView({ block: 'nearest', inline: 'center' }); };
new MutationObserver(keepChip).observe($('.chips'), { subtree: true, attributes: true, attributeFilter: ['class'] }); keepChip();
