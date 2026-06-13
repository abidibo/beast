import json, http.server, urllib.parse

class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        q = urllib.parse.parse_qs(u.query).get('q', [''])[0]
        print(f"MOCK got query: {q!r}", flush=True)
        body = json.dumps({
            "query": q,
            "results": [
                {"title": "Nobel Prize in Physics 2025 - NobelPrize.org",
                 "url": "https://www.nobelprize.org/prizes/physics/2025/summary/",
                 "content": "The Nobel Prize in Physics 2025 was awarded to John Clarke, Michel H. Devoret and John M. Martinis for the discovery of macroscopic quantum mechanical tunnelling and energy quantisation in an electric circuit."},
                {"title": "Physics Nobel goes to quantum circuit pioneers",
                 "url": "https://example.org/news",
                 "content": "Clarke, Devoret and Martinis share the 2025 physics prize for superconducting circuit experiments."}
            ]}).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, *a): pass

http.server.HTTPServer(('127.0.0.1', 8899), H).serve_forever()
