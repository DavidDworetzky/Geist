from app.services.job_queue import JobWorker
from scripts.native_feature_smoke import verify, write_fixtures


def test_native_smoke(workspace_client, tmp_path):
    write_fixtures(tmp_path)
    assert (tmp_path / "sample.png").read_bytes().startswith(b"\x89PNG")
    verify(workspace_client, process_job=JobWorker().run_once)
