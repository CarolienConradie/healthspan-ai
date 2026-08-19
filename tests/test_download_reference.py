"""Tests for cross-cycle reference file downloading.

The drug classification is published once for all cycles, so it does not fit
the per-cycle download loop. It was briefly fetched by hand, which meant a
fresh clone would build a dataset silently missing antidepressant use — the
pipeline would succeed and quietly lose a variable. These tests pin that it is
part of the automated download and that a failure is visible.
"""

from __future__ import annotations

from src.data import download
from src.utils.config import get_config


def test_config_declares_the_drug_classification():
    """The reference file must be declared, not implied by a manual step."""
    references = get_config().reference_files
    assert "drug_classification" in references
    spec = references["drug_classification"]
    assert spec["file"] == "RXQ_DRUG"
    assert spec["year"] == 1988


def test_reference_url_matches_the_published_location():
    cfg = get_config()
    spec = cfg.reference_files["drug_classification"]
    url = cfg.base_url.format(year=spec["year"], file=spec["file"])
    assert url.endswith("/1988/DataFiles/RXQ_DRUG.XPT")


def test_download_records_provenance(tmp_path, monkeypatch):
    """A downloaded reference file must land in the manifest with its hash."""
    monkeypatch.setattr(download, "external_dir", lambda: tmp_path)

    def fake_download(url, dest, **kwargs):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"fake-xpt-content")
        return True

    monkeypatch.setattr(download, "download_file", fake_download)

    manifest = download.download_reference_files(get_config(), {}, skip_existing=False)
    entry = manifest["external/RXQ_DRUG.XPT"]
    assert entry["reference"] == "drug_classification"
    assert entry["sha256"]
    assert entry["size_bytes"] == len(b"fake-xpt-content")
    assert entry["url"].endswith("RXQ_DRUG.XPT")


def test_failed_download_is_reported_not_recorded(tmp_path, monkeypatch):
    """A failure must leave no manifest entry, so it cannot look like success."""
    monkeypatch.setattr(download, "external_dir", lambda: tmp_path)
    monkeypatch.setattr(download, "download_file", lambda url, dest, **kw: False)

    manifest = download.download_reference_files(get_config(), {}, skip_existing=False)
    assert "external/RXQ_DRUG.XPT" not in manifest


def test_existing_file_is_not_refetched(tmp_path, monkeypatch):
    """Re-running the pipeline must not re-download an unchanged reference."""
    monkeypatch.setattr(download, "external_dir", lambda: tmp_path)
    (tmp_path / "RXQ_DRUG.XPT").write_bytes(b"already-here")

    calls: list[str] = []

    def counting_download(url, dest, **kwargs):
        calls.append(url)
        return True

    monkeypatch.setattr(download, "download_file", counting_download)
    existing = {"external/RXQ_DRUG.XPT": {"sha256": "abc"}}
    download.download_reference_files(get_config(), existing, skip_existing=True)
    assert calls == []


def test_medications_degrade_without_the_classification(tmp_path, monkeypatch):
    """Missing the reference file yields no antidepressants, not a crash."""
    from src.data import medications

    monkeypatch.setattr(medications, "external_dir", lambda: tmp_path)
    assert medications.antidepressant_drug_ids() == set()
