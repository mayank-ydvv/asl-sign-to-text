// Feeds a list of labelled video files through the app's real "Open a video file" path and
// collects the words it adds. Dev/test only; nothing here ships in the app.
//
// 1. Put the clips and a list.json ([{ "word": "book", "file": "book__abc.mp4", "dur": 12 }, ...])
//    in a folder the page can fetch, e.g. dist/e2e-data/yt/ served by `npm run preview`
//    (use the preview build: the dev server reloads the page when a source file changes).
// 2. Open the app, paste this file into the DevTools console, then read window.__yt when
//    window.__yt.done is true. Clips play in real time; keep the tab visible (hidden tabs pause).
window.__yt = { done: false, i: 0, results: [] };
(async (dir = '/e2e-data/yt/') => {
  const list = await (await fetch(dir + 'list.json')).json();
  window.__yt.n = list.length;
  const input = document.getElementById('file-input');
  const msg = document.getElementById('video-msg');
  const fpsChip = document.getElementById('chip-fps');
  for (const c of list) {
    window.__yt.i++;
    document.getElementById('btn-clear').click();
    const blob = await (await fetch(dir + c.file, { cache: 'no-store' })).blob();
    const dt = new DataTransfer();
    dt.items.add(new File([blob], c.file, { type: 'video/mp4' }));
    msg.textContent = '';
    input.files = dt.files;
    input.dispatchEvent(new Event('change'));
    const fps = [];
    const t0 = performance.now();
    await new Promise((resolve) => {
      const iv = setInterval(() => {
        const f = parseFloat(fpsChip.textContent);
        if (f > 0) fps.push(f);
        const failed = document.getElementById('video-cover').classList.contains('error');
        if (msg.textContent.startsWith('The video has finished') || failed ||
            performance.now() - t0 > (c.dur + 30) * 1000) {
          clearInterval(iv);
          resolve();
        }
      }, 250);
    });
    const words = [...document.querySelectorAll('#sentence .word-chip')].map((e) => e.textContent);
    window.__yt.results.push({
      ...c, words, hit: words.includes(c.word), first: words[0] ?? null,
      fps: fps.length ? +(fps.reduce((a, b) => a + b, 0) / fps.length).toFixed(1) : 0,
      error: msg.textContent.startsWith('The video has finished') ? '' : msg.textContent,
    });
  }
  window.__yt.done = true;
})().catch((e) => {
  window.__yt.error = String(e);
});
