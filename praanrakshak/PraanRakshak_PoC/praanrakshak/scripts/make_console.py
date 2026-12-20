"""Build console/index.html: a self-contained mock control-room screen showing incoming tickets."""
import json
from pathlib import Path

TEMPLATE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PraanRakshak: control-room console (mock)</title>
<style>
:root{--bg:#f4f6f9;--card:#fff;--ink:#16202b;--mute:#5b6775;--line:#d9dee5;--blue:#1f5fa8;--red:#c0392b;--amber:#b7791f;--green:#2a7f3f}
@media (prefers-color-scheme:dark){:root{--bg:#10151c;--card:#18202a;--ink:#e8edf3;--mute:#9aa7b5;--line:#2a3441;--blue:#6aa7ee;--red:#ff7b6b;--amber:#f0b45a;--green:#58c27a}}
*{box-sizing:border-box}body{margin:0;font:15px/1.45 system-ui,Segoe UI,Arial,sans-serif;background:var(--bg);color:var(--ink)}
header{padding:14px 20px;border-bottom:1px solid var(--line);display:flex;justify-content:space-between;align-items:center;background:var(--card)}
h1{font-size:17px;margin:0}.tag{font-size:12px;color:var(--mute)}
main{display:grid;grid-template-columns:320px 1fr;gap:16px;padding:16px;max-width:1200px;margin:auto}
@media(max-width:800px){main{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px}
.t{width:100%;text-align:left;background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px;margin-bottom:8px;color:var(--ink);cursor:pointer;font:inherit}
.t[aria-pressed=true]{outline:2px solid var(--blue)}.b{display:inline-block;border-radius:4px;padding:1px 7px;font-size:12px;font-weight:600;color:#fff}
.HIGH{background:var(--red)}.LOW{background:var(--amber)}
dl{display:grid;grid-template-columns:150px 1fr;gap:4px 12px;margin:10px 0}dt{color:var(--mute)}dd{margin:0}
button.a{font:inherit;border:1px solid var(--blue);background:var(--blue);color:#fff;border-radius:6px;padding:7px 12px;cursor:pointer;margin-right:8px}
button.a.alt{background:transparent;color:var(--blue)}
#log{font-size:13px;color:var(--mute);margin-top:10px}svg{width:100%;height:auto;display:block}
.warn{font-size:12px;color:var(--mute);padding:0 16px 16px;max-width:1200px;margin:auto}
</style></head><body>
<header><h1>PraanRakshak: incoming crash-suspect tickets</h1><span class="tag">MOCK CONSOLE. Corridor and assets are illustrative sample data.</span></header>
<main><section aria-label="Ticket list"><div id="list"></div></section>
<section class="card" id="detail"></section></main>
<p class="warn">Prototype for the Road Safety Hackathon 2027. Not connected to NHAI 1033, 112 or any real ambulance service. Dispatch buttons only change the on-screen status.</p>
<script>
const DATA = __DATA__;
const list=document.getElementById('list'), detail=document.getElementById('detail');
let sel=0; const status={};
function map(t){
  const c=DATA.corridor, W=640,H=150,x0=30,x1=W-30,y=70,len=c.polyline[c.polyline.length-1][2];
  const X=k=>x0+(x1-x0)*k/len; let s=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Corridor schematic with incident position">`;
  s+=`<line x1="${x0}" y1="${y}" x2="${x1}" y2="${y}" stroke="var(--mute)" stroke-width="5" stroke-linecap="round"/>`;
  c.plazas.forEach(p=>{s+=`<rect x="${X(p.chainage_km)-5}" y="${y-14}" width="10" height="10" fill="var(--blue)"/><text x="${X(p.chainage_km)}" y="${y-20}" font-size="11" text-anchor="middle" fill="var(--mute)">${p.name.replace(' (sample)','')}</text>`});
  c.assets.forEach(a=>{s+=`<text x="${X(a.chainage_km)}" y="${y+28}" font-size="16" text-anchor="middle">+</text><text x="${X(a.chainage_km)}" y="${y+44}" font-size="10" text-anchor="middle" fill="var(--mute)">${a.id}</text>`});
  const ix=X(t.corridor.chainage_km), col=t.tier=='HIGH'?'var(--red)':'var(--amber)';
  const ac=c.assets.find(a=>a.id==t.suggested_asset.id);
  s+=`<line x1="${X(ac.chainage_km)}" y1="${y+8}" x2="${ix}" y2="${y+8}" stroke="var(--green)" stroke-width="2" stroke-dasharray="5 4"/>`;
  s+=`<circle cx="${ix}" cy="${y}" r="9" fill="${col}"/><text x="${ix}" y="${y+4}" font-size="11" fill="#fff" text-anchor="middle" font-weight="700">!</text>`;
  s+=`<text x="${ix}" y="${y+78}" font-size="11" text-anchor="middle" fill="var(--ink)">km ${t.corridor.chainage_km}</text></svg>`; return s;}
function render(){
  list.innerHTML=''; DATA.tickets.forEach((t,i)=>{const b=document.createElement('button');b.className='t';b.setAttribute('aria-pressed',i==sel);
    b.innerHTML=`<span class="b ${t.tier}">${t.tier}</span> <b>${t.ticket_id}</b><br><span class="tag">${t.created_at.slice(11,19)} · ${t.corridor.reference}</span><br><span class="tag">${status[t.ticket_id]||t.status}</span>`;
    b.onclick=()=>{sel=i;render()};list.appendChild(b)});
  const t=DATA.tickets[sel]; const st=status[t.ticket_id]||t.status;
  detail.innerHTML=`<div style="display:flex;justify-content:space-between;align-items:center"><h2 style="margin:0;font-size:18px">${t.ticket_id} <span class="b ${t.tier}">${t.tier} · confidence ${t.confidence}</span></h2><b>${st}</b></div>
  <p>${t.summary}</p>${map(t)}
  <dl><dt>Operator action</dt><dd>${t.operator_action}</dd><dt>Location</dt><dd>${t.location.lat}, ${t.location.lon} (±${t.location.accuracy_m} m) · <a href="${t.location.map_link}" target="_blank" rel="noopener">open map</a></dd>
  <dt>Suggested asset</dt><dd>${t.suggested_asset.name}, ${t.suggested_asset.distance_km} km away, ETA ≈ ${t.suggested_asset.eta_min_estimate} min <span class="tag">(${t.suggested_asset.eta_basis})</span></dd>
  <dt>Evidence</dt><dd>peak ${t.evidence.peak_g} g · speed ${t.evidence.speed_before_kmh} → ${t.evidence.speed_after_kmh} km/h · still ${Math.round(t.evidence.still_fraction*100)}% · phone turned ${t.evidence.tilt_deg}°</dd>
  <dt>Vehicle</dt><dd>${t.vehicle}</dd></dl>
  <button class="a" id="cb">Call rider back</button><button class="a" id="dp">Dispatch ambulance</button><button class="a alt" id="fa">Mark false alarm</button><div id="log"></div>`;
  const log=m=>document.getElementById('log').textContent=m;
  document.getElementById('cb').onclick=()=>{status[t.ticket_id]='CALL-BACK IN PROGRESS';log('Calling rider (mock)...');render()};
  document.getElementById('dp').onclick=()=>{status[t.ticket_id]='AMBULANCE DISPATCHED (mock)';render()};
  document.getElementById('fa').onclick=()=>{status[t.ticket_id]='CLOSED: FALSE ALARM';render()};}
render();
</script></body></html>'''


def build(tickets, corridor, path):
    data = json.dumps({"tickets": tickets, "corridor": corridor})
    Path(path).write_text(TEMPLATE.replace("__DATA__", data))
