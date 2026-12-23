/* The drawing of scMetaIntel-Hub: the first of its two searches, running on the titles of 214 public studies.
   The rule is that of the software (retrieve.py): the question and the record are put in lower case and split at spaces;
   the score of a record is the number of times that words of the question occur in it. The software reads the whole record,
   this page only its title. studies.json holds accession, title, organism and kind (0 RNA, 1 ATAC). */
(async () => {
  const box = document.getElementById('drawing'), ask = box?.querySelector('input'); if (!ask) return;
  const $ = (s) => box.querySelector(s), esc = (s) => s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const all = await fetch('studies.json').then((r) => r.json()), bags = all.map((s) => { const m = new Map(); for (const w of s[1].toLowerCase().split(/\s+/)) m.set(w, (m.get(w) || 0) + 1); return m; });
  const field = $('.field'), wells = all.map((s, i) => { const e = document.createElement('i'); if (s[3]) e.className = 'is-atac'; e.dataset.i = i; field.append(e); return e; });
  let words = [], typed = [], hits = [], shown = 5, missed = -1;
  const color = (k) => (k < 6 ? `var(--w${k})` : 'var(--soft)'), many = (n, one, more) => `${n} ${n === 1 ? one : more}`;
  const pie = (i) => { const total = words.reduce((n, w) => n + (bags[i].get(w) || 0), 0); let at = 0; return total ? `conic-gradient(${words.map((w, k) => { const c = bags[i].get(w); if (!c) return ''; const from = at; at += 100 * c / total; return `${color(k)} ${from.toFixed(1)}% ${at.toFixed(1)}%`; }).filter(Boolean).join(',')})` : ''; };
  const mark = (title) => title.split(/(\s+)/).map((t) => { const k = words.indexOf(t.toLowerCase()); return k < 0 ? esc(t) : `<mark style="--c:${color(k)}">${esc(t)}</mark>`; }).join('');
  const line = (i) => `<a href="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=${all[i][0]}">${all[i][0]}</a> <span>${all[i][2].toLowerCase()}, ${all[i][3] ? 'ATAC' : 'RNA'}</span> <span class="title">${mark(all[i][1])}</span>`;

  // what the software reads from the question when no language model is at hand: organism and assay, by fixed rules
  function reads(q) {
    const o = /human|homo sapiens/.test(q) ? 'Homo sapiens' : /mouse|mus musculus/.test(q) ? 'Mus musculus' : '', a = [['scatac', 'scATAC-seq'], ['cite-seq', 'CITE-seq'], ['multiome', 'Multiome'], ['spatial', 'Spatial'], ['scrna', 'scRNA-seq']].find((x) => q.includes(x[0]));
    return [o && ['organism', o], a && ['assay', a[1]]].filter(Boolean).map(([k, v]) => `<li><b>${v}</b> read as ${k}</li>`).join('');
  }
  function list() {
    $('.hits').innerHTML = hits.slice(0, shown).map((i) => `<li data-i="${i}"><i class="${all[i][3] ? 'is-atac' : ''}" style="background:${pie(i)}"></i><p>${line(i)}</p></li>`).join('');
    const more = $('[data-more]'); more.hidden = shown >= hits.length; if (!more.hidden) more.textContent = `Show ${Math.min(10, hits.length - shown)} more`;
  }
  function search(q) {
    typed = q.trim() ? q.trim().split(/\s+/).filter((w, i, l) => l.findIndex((x) => x.toLowerCase() === w.toLowerCase()) === i).slice(0, 12) : []; words = typed.map((w) => w.toLowerCase()); q = q.trim().toLowerCase();
    const score = all.map((_, i) => words.reduce((n, w) => n + (bags[i].get(w) || 0), 0));
    hits = all.map((_, i) => i).filter((i) => score[i]).sort((a, b) => score[b] - score[a] || a - b);
    wells.forEach((e, i) => { e.style.background = pie(i); e.dataset.n = Math.min(3, score[i]); });
    $('.words').innerHTML = words.map((w, k) => `<li style="--c:${color(k)}"><b>${esc(typed[k])}</b> ${many(bags.filter((m) => m.has(w)).length, 'title', 'titles')}</li>`).join('');
    $('.reads').innerHTML = reads(q);
    $('.sum').innerHTML = hits.length ? `<b>${hits.length} of ${all.length}</b> titles share a word with the question. Most shared words first:` : words.length ? 'No title shares a word with this question.' : 'Type a question, for example an organism, a tissue and an assay.';
    shown = 5; list();
    const known = [...box.querySelectorAll('[data-try]')].find((b) => b.dataset.try.toLowerCase() === words.join(' ')); missed = known ? all.findIndex((s) => s[0] === known.dataset.miss) : -1;
    const often = words.map((w, k) => [bags.filter((m) => m.has(w)).length, typed[k]]).sort((a, b) => b[0] - a[0])[0];
    $('.miss').innerHTML = known ? known.dataset.why + ' The second search of the software compares meanings and is there for such cases.'
      : (often && often[0] > 60 ? `Every word counts the same: <q>${esc(often[1])}</q> is in ${often[0]} titles. ` : 'Words count only if they are written alike: <q>pulmonary</q> is not <q>lung</q>, and <q>CD8+</q> is not <q>CD8</q>. ') + 'The second search of the software compares meanings.';
    wells.forEach((e, i) => e.classList.toggle('is-missed', i === missed)); say(missed);
  }
  const say = (i) => { $('.tip').innerHTML = i >= 0 ? line(i) : 'Pick a well to read its title.'; };
  // in the field the whole square around a well counts, because most wells are drawn small; a finger can also move along them
  const under = (e) => { const b = field.getBoundingClientRect(), n = getComputedStyle(field).gridTemplateColumns.split(' ').length, c = Math.floor((e.clientX - b.left) / b.width * n), r = Math.floor((e.clientY - b.top) / b.width * n); return c >= 0 && c < n && wells[r * n + c] ? r * n + c : undefined; };
  const point = (e) => { const inside = e.target.closest?.('.field'), i = inside ? under(e) : e.target.closest?.('[data-i]')?.dataset.i; if (i !== undefined && wells[i].matches('.is-here')) return; box.querySelectorAll('.is-here').forEach((x) => x.classList.remove('is-here')); if (i === undefined) return; wells[i].classList.add('is-here'); if (inside) say(+i); };
  box.addEventListener('pointerover', point); field.addEventListener('pointermove', point); field.addEventListener('click', point);
  field.addEventListener('pointerleave', (e) => { if (e.pointerType === 'mouse') { box.querySelectorAll('.is-here').forEach((x) => x.classList.remove('is-here')); say(missed); } });
  ask.addEventListener('input', () => search(ask.value)); ask.form.addEventListener('submit', (e) => e.preventDefault());
  box.addEventListener('click', (e) => {
    const t = e.target.closest('[data-try]'); if (t) { ask.value = t.dataset.try; search(ask.value); }
    if (e.target.closest('[data-more]')) { const n = shown; shown += 10; list(); $(`.hits li:nth-child(${n + 1}) a`)?.focus(); }
  });
  search(ask.value); requestAnimationFrame(() => box.classList.add('is-ready'));
})();
