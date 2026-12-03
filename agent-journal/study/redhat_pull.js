// Red Hat issue text for the agent study (4 Dec 2026). Run in the browser console on https://redhat.atlassian.net
// (no login). Replace IDS below with the id list, wait until window.__RH.done is true, then run the export at the end.
window.__RH = {done:false, issues:{}, errors:[], fetched:0};
(async () => {
  const ids = IDS /* the committed issue ids of the 150 sampled Red Hat sprints: print them with python -c "import pandas as pd; p=pd.read_csv('study/data/redhat/points.csv'); i=pd.read_csv('<journal>/data/redhat_clean/issue_frame.csv'); print(sorted(i[i.sprint_id.isin(p.sprint_id)].issue.unique().tolist()))" */;
  const L = 1500, F = new Set(['summary','description']);
  const get = async (u) => { for (let a=0;a<6;a++){ try{ const r=await fetch(u); if(r.ok) return r.json(); if(r.status===429) await new Promise(z=>setTimeout(z,10000)); }catch(e){} await new Promise(z=>setTimeout(z,2000*(a+1))); } return null; };
  const keep = (h) => h.items.filter(i=>F.has(i.field)).map(i=>({f:i.field, t:h.created, from:(i.fromString||'').slice(0,L), to:(i.toString||'').slice(0,L)}));
  for (let s=0; s<ids.length; s+=100) {
    const chunk = ids.slice(s, s+100);
    const j = await get('/rest/api/2/search/jql?jql=' + encodeURIComponent('id in (' + chunk.join(',') + ')') + '&fields=summary,description,created,resolutiondate&expand=changelog&maxResults=100');
    if (!j) { window.__RH.errors.push('batch '+s); continue; }
    for (const is of j.issues) {
      let ch = is.changelog ? is.changelog.histories.flatMap(keep) : [];
      if (is.changelog && is.changelog.total > is.changelog.histories.length) {
        ch = []; let st = 0, last = false;
        while (!last) { const c = await get('/rest/api/2/issue/' + is.id + '/changelog?startAt=' + st + '&maxResults=100'); if (!c) { window.__RH.errors.push('cl '+is.id); break; } ch.push(...c.values.flatMap(keep)); st += c.values.length; last = c.isLast || c.values.length === 0; }
      }
      window.__RH.issues[is.id] = {k: is.key, s: (is.fields.summary||'').slice(0,L), d: (is.fields.description||'').slice(0,L), c: is.fields.created, r: is.fields.resolutiondate, ch};
    }
    window.__RH.fetched = Object.keys(window.__RH.issues).length;
  }
  window.__RH.missing = ids.filter(i => !window.__RH.issues[i]);
  window.__RH.done = true;
})();
'started'
// Export (after __RH.done): texts cut to 800 characters, gzipped, downloaded as redhat_text_pull_<date>.json.gz
// const T=800,I={}; for (const [id,x] of Object.entries(window.__RH.issues)) I[id]={k:x.k,s:x.s.slice(0,T),d:x.d.slice(0,T),c:x.c,r:x.r,ch:x.ch.map(c=>({f:c.f,t:c.t,from:c.from.slice(0,T),to:c.to.slice(0,T)}))};
// const p=JSON.stringify({pulled:new Date().toISOString(),origin:location.origin,missing:window.__RH.missing,cut_chars:T,issues:I});
// const b=await new Response(new Blob([p]).stream().pipeThrough(new CompressionStream('gzip'))).blob();
// const a=document.createElement('a'); a.href=URL.createObjectURL(b); a.download='redhat_text_pull.json.gz'; a.click();
