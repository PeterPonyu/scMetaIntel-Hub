/* Copy buttons for the code on the page. Without this script the code can still be selected by hand. */
for (const pre of document.querySelectorAll('.code pre')) {
  const box = pre.parentElement, title = box.querySelector('h3'), b = document.createElement('button');
  b.type = 'button'; b.className = 'copy'; b.setAttribute('aria-label', 'Copy the code: ' + title.textContent);
  b.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" aria-hidden="true"><rect x="8.5" y="8.5" width="12" height="12" rx="2"/><path d="M15.5 5.5V4A1.5 1.5 0 0 0 14 2.5H5A1.5 1.5 0 0 0 3.5 4v9A1.5 1.5 0 0 0 5 14.5h.5"/></svg><span aria-live="polite">Copy</span>';
  const say = b.querySelector('span'); let wait;
  b.addEventListener('click', async () => {
    let done = true;
    try { await navigator.clipboard.writeText(pre.textContent); } catch { const r = document.createRange(); r.selectNodeContents(pre); const s = getSelection(); s.removeAllRanges(); s.addRange(r); done = document.execCommand('copy'); }
    say.textContent = done ? 'Copied' : 'Selected'; clearTimeout(wait); wait = setTimeout(() => { say.textContent = 'Copy'; }, 1800);
  });
  title.after(b);
}
// a block that is wider than the page can be scrolled with the keyboard, too
const reach = () => { for (const e of document.querySelectorAll('pre.f-code,.f-tablebox')) { if (e.scrollWidth > e.clientWidth + 1) { e.tabIndex = 0; e.setAttribute('role', 'region'); e.setAttribute('aria-label', (e.closest('.code')?.querySelector('h3') || e.closest('section')?.querySelector('h2')).textContent); } else { e.removeAttribute('tabindex'); e.removeAttribute('role'); e.removeAttribute('aria-label'); } } };
reach(); addEventListener('resize', reach); document.fonts?.ready.then(reach);
