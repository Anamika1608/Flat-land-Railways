"""
Interactive local demo of the railway rescheduling simulation.

    python serve_demo.py            # then open http://localhost:8000

Choose the number of trains, the scenario seed and the breakdowns in the
browser; the selected approaches (FCFS, Priority, PPO, MAPPO) are run live in
Flatland on that scenario and shown side by side in the replay view
(same page as `python visualize.py --compare ...`).

Uses only the Python standard library on top of the project's requirements.
Results are cached, so opening the same settings again is instant.
"""

import argparse
import html
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlencode, urlparse

from visualization.replay import DESCRIPTIONS, DISPLAY_NAMES, build_comparison

APPROACHES = ["fcfs", "priority", "ppo", "mappo"]
EXAMPLES = [  # (label, settings): test scenarios where the approaches clearly differ
    ("Scenario 28, 8 trains: PPO 4, FCFS 107, MAPPO 117, Priority 130", dict(trains=8, seed=28, disruptions=1, duration=20)),
    ("Scenario 27, 8 trains: PPO 39, Priority 56, FCFS 87, MAPPO 87", dict(trains=8, seed=27, disruptions=1, duration=20)),
    ("Scenario 19, 12 trains: PPO 77, MAPPO 135, FCFS 406, Priority 456", dict(trains=12, seed=19, disruptions=1, duration=20)),
    ("Scenario 28, 12 trains: PPO 5, MAPPO 66, FCFS 67, Priority 422", dict(trains=12, seed=28, disruptions=1, duration=20)),
]
LIMITS = {"trains": (2, 24), "seed": (0, 9999), "disruptions": (0, 4), "duration": (1, 100)}
DEFAULTS = dict(trains=8, seed=28, disruptions=1, duration=20)

_cache = {}
_lock = threading.Lock()   # one simulation at a time (CPU bound)

STYLE = """
:root{color-scheme:dark;--bg:#0b1120;--panel:#121c2e;--line:#26364d;--muted:#91a4bd;--text:#e6eef8;--accent:#e8a317}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px/1.5 Inter,Segoe UI,Arial,sans-serif}
main{max-width:860px;margin:auto;padding:28px 18px}
h1{font-size:24px;margin:0 0 4px}p.sub{color:var(--muted);margin:0 0 22px}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:13px;padding:18px;margin-bottom:16px}
.panel h2{font-size:13px;text-transform:uppercase;letter-spacing:.08em;color:#b7c7dc;margin:0 0 14px}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}
label{display:block;color:var(--muted);font-size:13px;margin-bottom:5px}
input[type=number]{width:100%;padding:9px 10px;background:#0c1525;color:var(--text);border:1px solid #344760;border-radius:8px;font-size:15px}
.checks{display:flex;gap:18px;flex-wrap:wrap}.checks label{display:flex;gap:8px;align-items:center;color:var(--text);font-size:15px;margin:0}
.hint{color:var(--muted);font-size:12px;margin-top:4px}
button,a.btn{background:var(--accent);color:#13294b;border:0;border-radius:8px;padding:11px 18px;font-weight:700;font-size:15px;cursor:pointer;text-decoration:none;display:inline-block}
ul.examples{list-style:none;margin:0;padding:0;display:grid;gap:8px}
ul.examples a{display:block;padding:10px 12px;background:#0c1525;border:1px solid var(--line);border-radius:8px;color:var(--text);text-decoration:none}
ul.examples a:hover,button:hover{filter:brightness(1.1)}
.note{color:var(--muted);font-size:13px}
@media(max-width:640px){.grid{grid-template-columns:1fr}}
"""


def _page(body, title="Railway Rescheduling Demo"):
    return (f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' "
            f"content='width=device-width,initial-scale=1'><title>{title}</title><style>{STYLE}</style></head>"
            f"<body><main>{body}</main></body></html>")


def _form_page():
    def field(name, label, hint):
        lo, hi = LIMITS[name]
        return (f"<div><label for='{name}'>{label}</label><input id='{name}' name='{name}' type='number' min='{lo}' "
                f"max='{hi}' value='{DEFAULTS[name]}' required><div class='hint'>{hint}</div></div>")
    checks = "".join(
        f"<label><input type='checkbox' name='approach' value='{a}' checked> {DISPLAY_NAMES[a]}</label>"
        for a in APPROACHES)
    examples = "".join(
        f"<li><a href='/run?{urlencode({**s, 'approach': APPROACHES}, doseq=True)}'>{html.escape(label)}</a></li>"
        for label, s in EXAMPLES)
    desc = "".join(f"<li><b>{DISPLAY_NAMES[a]}</b>: {html.escape(DESCRIPTIONS[a])}</li>" for a in APPROACHES)
    body = f"""
<h1>Railway Traffic Rescheduling: Live Simulation</h1>
<p class='sub'>Runs the approaches on the same Flatland scenario and shows them side by side.</p>
<form class='panel' action='/run' method='get'>
  <h2>Scenario settings</h2>
  <div class='grid'>
    {field("trains", "Number of trains", "2 to 24; the models were trained with 8")}
    {field("seed", "Scenario seed", "Fixes the network, timetable and breakdowns; test scenarios are 0 to 32")}
    {field("disruptions", "Number of breakdowns", "0 to 4")}
    {field("duration", "Breakdown length (steps)", "1 to 100; training used 20")}
  </div>
  <h2 style='margin-top:18px'>Approaches</h2>
  <div class='checks'>{checks}</div>
  <p style='margin:18px 0 0'><button type='submit'>Run simulation</button>
  <span class='note'>&nbsp; Takes about 5 to 30 seconds, depending on the number of trains.</span></p>
</form>
<div class='panel'><h2>Example scenarios</h2><ul class='examples'>{examples}</ul></div>
<div class='panel'><h2>The approaches</h2><ul>{desc}</ul></div>"""
    return _page(body)


def _parse(query):
    q = parse_qs(query)
    values = {}
    for name, (lo, hi) in LIMITS.items():
        try:
            v = int(q.get(name, [DEFAULTS[name]])[0])
        except ValueError:
            raise ValueError(f"{name} must be a whole number")
        if not lo <= v <= hi:
            raise ValueError(f"{name} must be between {lo} and {hi}")
        values[name] = v
    if values["disruptions"] > values["trains"]:
        raise ValueError("there cannot be more breakdowns than trains")
    approaches = [a for a in APPROACHES if a in q.get("approach", [])]
    if not approaches:
        raise ValueError("select at least one approach")
    return values, approaches


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, text):
        data = text.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/":
            return self._send(200, _form_page())
        if url.path != "/run":
            return self._send(404, _page("<h1>Not found</h1><p><a class='btn' href='/'>Back</a></p>"))
        try:
            values, approaches = _parse(url.query)
        except ValueError as error:
            return self._send(400, _page(f"<h1>Invalid settings</h1><p>{html.escape(str(error))}</p>"
                                         "<p><a class='btn' href='/'>Back</a></p>"))
        key = (tuple(sorted(values.items())), tuple(approaches))
        try:
            with _lock:
                if key not in _cache:
                    print(f"Running {approaches} on {values} ...", flush=True)
                    _cache[key] = build_comparison(values["trains"], values["seed"], values["disruptions"],
                                                   values["duration"], approaches)
            page = _cache[key]
        except Exception:
            traceback.print_exc()
            return self._send(500, _page("<h1>The simulation failed</h1><pre>"
                                         + html.escape(traceback.format_exc()) + "</pre>"
                                         "<p><a class='btn' href='/'>Back</a></p>"))
        bar = ("<div style='background:#121c2e;border-bottom:1px solid #26364d;padding:10px 24px'>"
               "<a href='/' style='color:#e8a317;font:600 14px Arial,sans-serif;text-decoration:none'>"
               "&larr; New simulation</a></div>")
        return self._send(200, page.replace("<body>", "<body>" + bar, 1))

    def log_message(self, fmt, *args):   # keep the console readable
        pass


def main():
    parser = argparse.ArgumentParser(description="Interactive local demo of the rescheduling simulation.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-open", action="store_true", help="do not open the browser")
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://localhost:{args.port}"
    print(f"Railway rescheduling demo running at {url}  (Ctrl+C to stop)", flush=True)
    if not args.no_open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
