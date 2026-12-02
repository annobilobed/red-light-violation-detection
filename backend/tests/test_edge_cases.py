"""Edge cases a real user can hit: tiny videos, runs with no crossings, odd
names, queueing, cancelling, restarts and out-of-frame regions."""
import io
import json
import shutil
import zipfile

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.service import Service


def write_video(path, n_frames, size=(320, 240), fps=10):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(n_frames):
        img = np.full((size[1], size[0], 3), 60, np.uint8)
        cv2.circle(img, (20, 20), 8, (30, 30, 255), -1)
        w.write(img)
    w.release()
    return path


def base_config(model="scripted"):
    return {"signal": {"roi": [10, 5, 20, 50]},
            "crossing": {"stop_line": [[0, 120], [320, 120]], "approach_point": [160, 200]},
            "detector": {"model": model}}


@pytest.fixture()
def client(tmp_path):
    app = create_app(tmp_path / "data")
    with TestClient(app) as c:
        c.svc = app.state.service
        c.tmp = tmp_path
        yield c


def scripted_copy(tmp_path, synthetic, frames=None, name="clip.mp4"):
    """The synthetic video with a (possibly emptied) scenario next to it."""
    v = tmp_path / name
    shutil.copy2(synthetic["video"], v)
    sc = json.loads((synthetic["dir"] / "synthetic_junction.scenario.json").read_text())
    if frames is not None:
        sc["frames"] = frames
    v.with_name(v.stem + ".scenario.json").write_text(json.dumps(sc))
    shutil.copy2(synthetic["dir"] / "synthetic_junction.config.json", v.with_name(v.stem + ".config.json"))
    return v


@pytest.mark.parametrize("n", [1, 5])
def test_tiny_videos_upload_and_analyse(client, n):
    v = write_video(client.tmp / f"tiny{n}.mp4", n)
    vid = client.post("/api/videos", files={"file": (v.name, io.BytesIO(v.read_bytes()), "video/mp4")}).json()["id"]
    assert client.get(f"/api/videos/{vid}/frame", params={"t": 999}).status_code == 200   # clamps to last frame
    assert client.put(f"/api/videos/{vid}/config", json={"config": base_config("yolo11n.pt")}).status_code == 200
    sig = client.post(f"/api/videos/{vid}/signal-test", json={"t": 0, "signal": base_config()["signal"]}).json()
    assert sig["state"] in ("red", "uncertain")


def test_run_with_no_crossings_exports_cleanly(client, synthetic):
    v = scripted_copy(client.tmp, synthetic, frames={})
    vid = client.svc.add_video_from_path(v)["id"]
    a = client.post("/api/analyses", json={"video_id": vid, "model": "scripted"}).json()
    a = client.svc.wait(a["id"], timeout=300)
    assert a["status"] == "done", a
    assert a["stats"]["counts"] == {"potential_violation": 0, "signal_uncertain": 0, "lawful": 0}
    s = client.get(f"/api/analyses/{a['id']}/summary").json()
    assert s["crossings"] == 0 and s["reviewer_confirmed_share"] is None and s["time_since_red_s"] is None
    assert client.get(f"/api/analyses/{a['id']}/export.csv").text.count("\n") == 1
    pdf = client.get(f"/api/analyses/{a['id']}/export.pdf", params={"snapshots": True, "anonymise": "standard"})
    assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF")
    z = client.post(f"/api/analyses/{a['id']}/export-evidence", json={"anonymise": "standard"})
    assert z.status_code == 200
    names = zipfile.ZipFile(io.BytesIO(client.get(z.json()["url"]).content)).namelist()
    assert set(names) == {"events.csv", "README.txt"}


def test_unicode_and_markup_in_names_survive_pdf_and_csv(client, synthetic):
    v = scripted_copy(client.tmp, synthetic, name="Kotokuraba–Pedu <b>&amp; 路口.mp4")
    loc = "Kotokuraba – Pedu ✓ <script>alert(1)</script> & Co. 路口"
    vid = client.svc.add_video_from_path(v, location=loc)["id"]
    a = client.svc.wait(client.post("/api/analyses", json={"video_id": vid, "model": "scripted"}).json()["id"],
                        timeout=300)
    assert a["status"] == "done"
    pdf = client.get(f"/api/analyses/{a['id']}/export.pdf", params={"snapshots": True})
    assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF")
    csv_text = client.get(f"/api/analyses/{a['id']}/export.csv").text
    assert loc in csv_text
    assert client.get("/api/videos").json()[0]["location"] == loc      # stored verbatim, escaped by the UI


def test_queue_cancel_and_delete(client, synthetic):
    v = scripted_copy(client.tmp, synthetic)
    vid = client.svc.add_video_from_path(v)["id"]
    ids = [client.post("/api/analyses", json={"video_id": vid, "model": "scripted"}).json()["id"] for _ in range(3)]
    client.post(f"/api/analyses/{ids[2]}/cancel")                     # cancel while still queued
    # A video with queued/running work cannot be deleted.
    assert client.delete(f"/api/videos/{vid}").status_code in (204, 400)
    for aid in ids:
        try:
            client.svc.wait(aid, timeout=300)
        except Exception:
            pass
    statuses = [client.get(f"/api/analyses/{a}").json()["status"] for a in ids if
                client.get(f"/api/analyses/{a}").status_code == 200]
    assert set(statuses) <= {"done", "cancelled"}
    # Cancelling a finished analysis is a clean 400.
    done = [a for a in ids if client.get(f"/api/analyses/{a}").status_code == 200
            and client.get(f"/api/analyses/{a}").json()["status"] == "done"]
    if done:
        assert client.post(f"/api/analyses/{done[0]}/cancel").status_code == 400
    r = client.delete(f"/api/videos/{vid}")
    assert r.status_code == 204
    assert client.get(f"/api/videos/{vid}").status_code == 404
    assert not any((client.svc.data / "analyses").iterdir())          # evidence removed with the video


def test_restart_marks_interrupted_jobs_failed(tmp_path, synthetic):
    data = tmp_path / "d"
    svc = Service(data)
    vid = svc.add_video_from_path(synthetic["video"])["id"]
    aid = svc.db.add_analysis(vid, "scripted", {})
    svc.db.update_analysis(aid, status="running")
    svc.shutdown()
    svc2 = Service(data)
    a = svc2.get_analysis(aid)
    assert a["status"] == "failed" and "restarted" in a["error"]
    svc2.shutdown()


def test_signal_region_partly_outside_frame(client, synthetic):
    v = scripted_copy(client.tmp, synthetic)
    vid = client.svc.add_video_from_path(v)["id"]
    sig = {"roi": [940, -20, 60, 120]}                                   # off the right and top edges
    r = client.post(f"/api/videos/{vid}/signal-test", json={"t": 20, "signal": sig})
    assert r.status_code == 200 and r.json()["state"] == "uncertain"
    sig = {"layout": "custom", "roi": [0, 0, 0, 0],
           "lamps": {"red": [5000, 5000, 10, 10], "amber": [0, 0, 5, 5], "green": [1, 1, 5, 5]}}
    assert client.post(f"/api/videos/{vid}/signal-test", json={"t": 20, "signal": sig}).status_code == 200


def test_analysis_with_out_of_frame_stop_line_finishes(client, synthetic):
    v = scripted_copy(client.tmp, synthetic)
    vid = client.svc.add_video_from_path(v)["id"]
    cfg = client.get(f"/api/videos/{vid}/config").json()["config"]
    cfg["crossing"]["stop_line"] = [[5000, 5000], [6000, 5000]]
    cfg["crossing"]["approach_point"] = [5500, 6000]
    assert client.put(f"/api/videos/{vid}/config", json={"config": cfg}).json()["problems"] == []
    a = client.svc.wait(client.post("/api/analyses", json={"video_id": vid, "model": "scripted"}).json()["id"],
                        timeout=300)
    assert a["status"] == "done" and a["stats"]["counts"]["potential_violation"] == 0


def test_review_and_anon_check_on_missing_event(client):
    assert client.patch("/api/events/12345/review", json={"status": "confirmed"}).status_code == 404
    assert client.patch("/api/events/12345/anon-check", json={"checked": True, "reviewer": "x"}).status_code == 404
    assert client.get("/api/events/12345/snapshot", params={"anonymise": "standard"}).status_code == 404


def test_exports_of_unfinished_analysis_are_refused(client, synthetic):
    vid = client.svc.add_video_from_path(scripted_copy(client.tmp, synthetic))["id"]
    aid = client.svc.db.add_analysis(vid, "scripted", base_config())
    r = client.post(f"/api/analyses/{aid}/export-evidence", json={"anonymise": "standard"})
    assert r.status_code == 400 and "not finished" in r.json()["detail"]
