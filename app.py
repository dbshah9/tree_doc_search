import requests
from flask import Flask, Response, abort, request

app = Flask(__name__)

ALLOWED_HOST = "downloads.regulations.gov"


@app.route("/preview")
def preview_document():
    doc_url = request.args.get("url")
    if not doc_url:
        abort(400, "Missing 'url' query parameter")

    # Only proxy requests to the allowed host
    from urllib.parse import urlparse
    parsed = urlparse(doc_url)
    if parsed.netloc != ALLOWED_HOST:
        abort(403, f"Only URLs from {ALLOWED_HOST} are allowed")

    try:
        upstream = requests.get(doc_url, stream=True, timeout=30)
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
