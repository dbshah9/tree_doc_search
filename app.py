import requests
from flask import Flask, Response, abort, request
from urllib.parse import urlparse

app = Flask(__name__)

ALLOWED_HOST = "downloads.regulations.gov"

FORWARD_HEADERS = ["User-Agent", "Accept", "Accept-Language", "Accept-Encoding", "Referer"]


@app.route("/preview")
def preview_document():
    doc_url = request.args.get("url")
    if not doc_url:
        abort(400, "Missing 'url' query parameter")

    parsed = urlparse(doc_url)
    if parsed.netloc != ALLOWED_HOST:
        abort(403, f"Only URLs from {ALLOWED_HOST} are allowed")

    # Forward browser headers so CloudFront doesn't block the request
    proxy_headers = {h: request.headers[h] for h in FORWARD_HEADERS if h in request.headers}

    try:
        upstream = requests.get(doc_url, headers=proxy_headers, stream=True, timeout=30)
        upstream.raise_for_status()
    except requests.RequestException as e:
        abort(502, f"Failed to fetch document: {e}")

    content_type = upstream.headers.get("Content-Type", "application/octet-stream")

    def generate():
        for chunk in upstream.iter_content(chunk_size=8192):
            yield chunk

    response = Response(generate(), status=upstream.status_code, content_type=content_type)
    # Force inline display so the browser previews instead of downloading
    response.headers["Content-Disposition"] = "inline"
    response.headers["X-Frame-Options"] = "SAMEORIGIN"
    return response


if __name__ == "__main__":
    app.run(debug=True)
