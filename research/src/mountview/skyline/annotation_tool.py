"""Click-to-annotate skyline tool for notebooks (ground truth is made BY A HUMAN on the photo, never from the DEM).

Colab: the HTML canvas sends the polyline back to Python through ``google.colab.output.register_callback``.
Elsewhere (plain Jupyter / VS Code): the same canvas shows the JSON in a text box -> copy it into ``parse_points_json``.
Controls: click = add a skyline point (left to right); 'Undo' / 'Clear'; 'Mark uncertain range' then two clicks (x0, x1) to
exclude a stretch hidden by cloud, building, trees...; 'Save'.
"""
from __future__ import annotations

import base64
import io
import json

from ..evaluation.annotations import SkylineAnnotation, validate_annotation


def annotation_from_points(photo_id, width, height, points, uncertain_ranges=(), annotator=None, uncertain_kinds=()) -> SkylineAnnotation:
    """points: [[x, y], ...] in image pixels (any order); duplicates in x are merged (last wins) so x is strictly increasing."""
    by_x = {}
    for x, y in points:
        by_x[round(float(x), 3)] = float(y)
    pts = [[x, by_x[x]] for x in sorted(by_x)]
    ann = SkylineAnnotation(photo_id, int(width), int(height), skyline=pts, uncertain_x_ranges=[[min(a, b), max(a, b)] for a, b in uncertain_ranges], annotator=annotator,
                            uncertain_kinds=list(uncertain_kinds))
    errs = validate_annotation(ann)
    if errs:
        raise ValueError("invalid annotation: " + "; ".join(errs))
    return ann


def parse_points_json(text, photo_id, width, height, annotator=None) -> SkylineAnnotation:
    d = json.loads(text)
    return annotation_from_points(photo_id, width, height, d["points"], d.get("uncertain", []), annotator, d.get("kinds", []))


def annotation_html(image, *, max_width=1000, callback="mv_save_annotation") -> str:
    im = image.copy(); W0, H0 = im.size
    if im.size[0] > max_width:
        im = im.resize((max_width, round(H0 * max_width / W0)))
    buf = io.BytesIO(); im.convert("RGB").save(buf, "JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode()
    cw, ch = im.size
    return f"""
<div style="font-family:sans-serif">
<canvas id="mvc" width="{cw}" height="{ch}" style="border:1px solid #888;cursor:crosshair;max-width:100%"></canvas><br>
<button id="mvu">Undo</button> <button id="mvx">Clear</button> <select id="mvk"><option>cloud</option><option>tree</option><option>building</option><option>wire_pole</option><option>haze</option><option>other</option></select> <button id="mvr">Mark hidden range</button> <button id="mvs">Save</button>
<span id="mvm" style="margin-left:1em;color:#555">click along the sky/ground boundary, left to right</span>
<textarea id="mvj" style="display:none;width:100%;height:5em"></textarea></div>
<script>
(function() {{
  const W0={W0}, H0={H0}, cw={cw}, ch={ch}, sc=W0/cw;
  const cv=document.getElementById('mvc'), ctx=cv.getContext('2d'), msg=document.getElementById('mvm');
  const img=new Image(); img.src='data:image/jpeg;base64,{b64}';
  let pts=[], unc=[], kinds=[], pend=null, mode='pt';
  function draw() {{
    ctx.drawImage(img,0,0);
    ctx.strokeStyle='#ffd23f'; ctx.lineWidth=2; ctx.beginPath();
    pts.slice().sort((a,b)=>a[0]-b[0]).forEach((p,i)=>{{ const x=p[0]/sc, y=p[1]/sc; i?ctx.lineTo(x,y):ctx.moveTo(x,y); }}); ctx.stroke();
    ctx.fillStyle='#ff3030'; pts.forEach(p=>ctx.fillRect(p[0]/sc-2,p[1]/sc-2,4,4));
    ctx.fillStyle='rgba(0,120,255,0.25)'; unc.forEach(r=>ctx.fillRect(r[0]/sc,0,(r[1]-r[0])/sc,ch));
  }}
  img.onload=draw;
  cv.onclick=e=>{{ const r=cv.getBoundingClientRect(), x=(e.clientX-r.left)*cw/r.width*sc, y=(e.clientY-r.top)*ch/r.height*sc;
    if(mode==='pt') pts.push([x,y]); else if(pend===null) {{ pend=x; msg.textContent='click the end of the uncertain range'; }} else {{ unc.push([Math.min(pend,x),Math.max(pend,x)]); kinds.push(document.getElementById('mvk').value); pend=null; mode='pt'; msg.textContent='range added'; }}
    draw(); }};
  document.getElementById('mvu').onclick=()=>{{ pts.pop(); draw(); }};
  document.getElementById('mvx').onclick=()=>{{ pts=[]; unc=[]; kinds=[]; draw(); }};
  document.getElementById('mvr').onclick=()=>{{ mode='unc'; pend=null; msg.textContent='click the start of the hidden range (choose its kind first)'; }};
  document.getElementById('mvs').onclick=()=>{{ const d=JSON.stringify({{points:pts,uncertain:unc,kinds:kinds,width:W0,height:H0}});
    if(window.google && google.colab) {{ google.colab.kernel.invokeFunction('{callback}',[d],{{}}); msg.textContent='saved to Python ('+pts.length+' points)'; }}
    else {{ const t=document.getElementById('mvj'); t.style.display='block'; t.value=d; msg.textContent='copy this JSON into parse_points_json()'; }} }};
}})();
</script>"""


def register_colab_callback(store: dict, callback="mv_save_annotation"):
    """In Colab, make the canvas 'Save' button fill ``store['json']``. Returns True when registered."""
    try:
        from google.colab import output
    except Exception:
        return False
    def _cb(data):
        store["json"] = data
    output.register_callback(callback, _cb)
    return True
