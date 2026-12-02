"""Security regression tests: every user-controlled input that could reach the
model loader, the file system, the database or an export is constrained."""
import csv
import io

import pytest
from fastapi.testclient import TestClient

from app.main import create_app


@pytest.fixture(scope="module")
def client(tmp_path_factory, synthetic):
    app = create_app(tmp_path_factory.mktemp("sec"))
    with TestClient(app) as c:
        c.svc = app.state.service
        c.vid = app.state.service.add_video_from_path(synthetic["video"], location="Synthetic")["id"]
        yield c


# ---------------------------------------------------------------- model loading

@pytest.mark.parametrize("model", ["/etc/passwd", "../../evil.pt", "/tmp/evil.pt", "yolo11x.pt",
                                   "https://example.com/m.pt"])
def test_analysis_rejects_models_not_offered(client, model):
    r = client.post("/api/analyses", json={"video_id": client.vid, "model": model})
    assert r.status_code == 400, r.text
    assert "model" in r.json()["detail"].lower()


def test_saved_config_cannot_smuggle_a_model_path(client):
    cfg = client.get(f"/api/videos/{client.vid}/config").json()["config"]
    cfg["detector"]["model"] = "/tmp/evil.pt"
    r = client.put(f"/api/videos/{client.vid}/config", json={"config": cfg})
    assert r.status_code == 400


@pytest.mark.parametrize("path", ["/tmp/evil.pt", "../../x.pt", "/etc/passwd"])
def test_signal_classifier_must_live_in_models_dir(client, path):
    sig = {"roi": [700, 60, 40, 110], "reader": "hybrid", "classifier": path}
    r = client.post(f"/api/videos/{client.vid}/signal-test", json={"t": 5, "signal": sig})
    assert r.status_code == 400
    cfg = client.get(f"/api/videos/{client.vid}/config").json()["config"]
    cfg["signal"].update(reader="hybrid", classifier=path)
    assert client.put(f"/api/videos/{client.vid}/config", json={"config": cfg}).status_code == 400


def test_tracker_must_be_a_known_id(client):
    r = client.post("/api/analyses", json={"video_id": client.vid, "model": "scripted",
                                           "tracker": "/etc/passwd.yaml"})
    assert r.status_code == 400


def test_accident_rejects_arbitrary_model(client):
    r = client.post("/api/accident", json={"video_id": client.vid, "collision_t": 5, "model": "/tmp/evil.pt"})
    assert r.status_code == 400


@pytest.mark.parametrize("device", ["cpu; rm -rf /", "../../x", "cuda:0,1,2,3" * 20])
def test_device_string_is_validated(client, device):
    r = client.post("/api/analyses", json={"video_id": client.vid, "model": "scripted", "device": device})
    assert r.status_code in (400, 422)


# ---------------------------------------------------------------- malformed input

@pytest.mark.parametrize("patch", [
    {"crossing": {"stop_line": "abc"}},
    {"crossing": {"stop_line": [[1, 2, 3]]}},
    {"crossing": {"approach_point": [1]}},
    {"crossing": {"approach_zone": [[0, 0], [1]]}},
    {"signal": {"roi": [1, 2]}},
    {"signal": {"roi": "x"}},
    {"signal": {"layout": "custom", "lamps": {"red": "x"}}},
    {"signal": {"sat_min": "high"}},
    {"frame_stride": 10_000},
    {"evidence": {"pre_s": -5}},
    {"detector": {"conf": 7}},
])
def test_malformed_config_gives_400_not_500(client, patch):
    cfg = client.get(f"/api/videos/{client.vid}/config").json()["config"]
    for k, v in patch.items():
        if isinstance(v, dict):
            cfg[k] = {**cfg[k], **v}
        else:
            cfg[k] = v
    r = client.put(f"/api/videos/{client.vid}/config", json={"config": cfg})
    assert r.status_code == 400, (patch, r.status_code, r.text)


@pytest.mark.parametrize("token", ["Infinity", "NaN", "-Infinity", "1e999"])
def test_non_finite_numbers_in_raw_json_rejected(client, token):
    import json
    cfg = client.get(f"/api/videos/{client.vid}/config").json()["config"]
    cfg["signal"]["min_score"] = "__X__"
    body = json.dumps({"config": cfg}).replace('"__X__"', token)
    r = client.put(f"/api/videos/{client.vid}/config", content=body, headers={"content-type": "application/json"})
    assert r.status_code == 400, r.text


def test_signal_test_with_bad_roi_is_400(client):
    r = client.post(f"/api/videos/{client.vid}/signal-test", json={"t": 1, "signal": {"roi": ["a", None, 3, 4]}})
    assert r.status_code == 400


def test_calibration_sample_count_is_capped(client):
    samples = [{"t": 1.0, "state": "green"}] * 5000
    r = client.post(f"/api/videos/{client.vid}/signal-calibrate",
                    json={"signal": {"roi": [700, 60, 40, 110]}, "samples": samples})
    assert r.status_code == 400 and "samples" in r.json()["detail"]


def test_text_fields_are_length_limited(client):
    r = client.patch(f"/api/videos/{client.vid}", json={"notes": "x" * 100_000})
    assert r.status_code in (400, 422)


# ---------------------------------------------------------------- uploads and files

def test_upload_size_limit(tmp_path, monkeypatch, synthetic):
    monkeypatch.setenv("RLV_MAX_UPLOAD_MB", "1")
    app = create_app(tmp_path)
    with TestClient(app) as c:
        big = io.BytesIO(b"\0" * (2 * 1024 * 1024))
        r = c.post("/api/videos", files={"file": ("big.mp4", big, "video/mp4")})
        assert r.status_code == 413
        assert not any((tmp_path / "videos").iterdir())   # partial file removed


def test_upload_filename_cannot_escape(client, synthetic):
    data = synthetic["video"].read_bytes()
    r = client.post("/api/videos", files={"file": ("../../../../tmp/pwn.mp4", io.BytesIO(data), "video/mp4")})
    assert r.status_code == 201
    stored = [p for p in (client.svc.data / "videos").iterdir() if p.name.endswith("pwn.mp4")]
    assert stored and all(p.parent == client.svc.data / "videos" for p in stored)


@pytest.mark.parametrize("rel", ["../app.db", "app.db", "videos/x.mp4", "accident/../app.db",
                                 "%2e%2e/app.db", "accident/%2e%2e/%2e%2e/etc/passwd"])
def test_file_route_only_serves_exports(client, rel):
    assert client.get(f"/api/files/{rel}").status_code == 404


def test_spa_route_does_not_serve_files_outside_static(client):
    r = client.get("/..%2f..%2fapp%2fservice.py")
    assert "class Service" not in r.text


# ---------------------------------------------------------------- exports

def test_csv_export_neutralises_spreadsheet_formulas(client, synthetic):
    vid = client.svc.add_video_from_path(synthetic["video"], location='=HYPERLINK("http://evil","x")')["id"]
    a = client.post("/api/analyses", json={"video_id": vid, "model": "scripted"}).json()
    client.svc.wait(a["id"], timeout=300)
    text = client.get(f"/api/analyses/{a['id']}/export.csv").text
    rows = list(csv.DictReader(io.StringIO(text)))
    assert rows and all(not r["location"].startswith(("=", "+", "-", "@")) for r in rows)
    assert rows[0]["location"].startswith("'=")


def test_health_does_not_leak_server_paths(client):
    assert "data_dir" not in client.get("/api/health").json()


# ---------------------------------------------------------------- stored data

def test_track_store_loads_without_pickle(tmp_path):
    import numpy as np

    from app.pipeline.crossing import Detection
    from app.pipeline.evidence import TrackStore
    s = TrackStore()
    s.add(3, [Detection(7, "car", 0.9, (1, 2, 3, 4))])
    s.save(tmp_path / "t.npz")
    data = np.load(tmp_path / "t.npz", allow_pickle=False)   # must not need pickle
    assert "classes" in data
    assert TrackStore.load(tmp_path / "t.npz").get(3)[0].cls == "car"


# ---------------------------------------------------------------- authentication

def test_password_protects_api_when_configured(tmp_path, monkeypatch):
    monkeypatch.setenv("RLV_PASSWORD", "correct horse battery staple")
    app = create_app(tmp_path)
    with TestClient(app) as c:
        assert c.get("/api/health").status_code == 200            # health stays open
        assert c.get("/api/videos").status_code == 401
        assert c.post("/api/login", json={"password": "wrong"}).status_code == 401
        r = c.post("/api/login", json={"password": "correct horse battery staple"})
        assert r.status_code == 200
        cookie = r.headers["set-cookie"].lower()
        assert "httponly" in cookie and "samesite=strict" in cookie
        assert c.get("/api/videos").status_code == 200
        c.post("/api/logout")
        assert c.get("/api/videos").status_code == 401


def test_forged_session_cookie_rejected(tmp_path, monkeypatch):
    monkeypatch.setenv("RLV_PASSWORD", "pw-123456")
    app = create_app(tmp_path)
    with TestClient(app) as c:
        c.cookies.set("rlv_session", "1999999999.deadbeef")
        assert c.get("/api/videos").status_code == 401


def test_require_auth_refuses_to_start_without_password(tmp_path, monkeypatch):
    monkeypatch.setenv("RLV_REQUIRE_AUTH", "1")
    monkeypatch.delenv("RLV_PASSWORD", raising=False)
    with pytest.raises(RuntimeError, match="RLV_PASSWORD"):
        create_app(tmp_path)


def test_cross_site_post_is_refused(client):
    r = client.post("/api/analyses", json={"video_id": client.vid, "model": "scripted"},
                    headers={"origin": "https://evil.example"})
    assert r.status_code == 403
    r = client.post("/api/analyses", json={"video_id": 999999, "model": "scripted"},
                    headers={"origin": "http://testserver"})
    assert r.status_code == 404   # same origin passes the check (then 404 for the unknown video)


def test_security_headers_present(client):
    h = client.get("/api/health").headers
    assert h["x-content-type-options"] == "nosniff" and h["x-frame-options"] == "DENY"


def test_short_password_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("RLV_PASSWORD", "short")
    with pytest.raises(RuntimeError, match="8 characters"):
        create_app(tmp_path)


def test_reverse_proxy_forwarded_host_is_accepted(client):
    r = client.post("/api/analyses", json={"video_id": 999999, "model": "scripted"},
                    headers={"origin": "https://rlv.example.org", "x-forwarded-host": "rlv.example.org"})
    assert r.status_code == 404      # passed the origin check


def test_allowed_origins_env(tmp_path, monkeypatch):
    monkeypatch.setenv("RLV_ALLOWED_ORIGINS", "https://dash.example.org")
    app = create_app(tmp_path)
    with TestClient(app) as c:
        r = c.post("/api/analyses", json={"video_id": 1}, headers={"origin": "https://dash.example.org"})
        assert r.status_code == 404
        r = c.post("/api/analyses", json={"video_id": 1}, headers={"origin": "https://other.example.org"})
        assert r.status_code == 403
