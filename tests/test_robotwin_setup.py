"""Offline checks for the simulator installation and version pins."""

import hashlib
import subprocess
from zipfile import ZipFile

import pytest

from scripts import setup_robotwin as setup


def test_revision_drift(tmp_path):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True).strip()

    git("init", "-q")
    source = tmp_path / "example.py"
    source.write_text("value = 1\n")
    git("add", "example.py")
    git("-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", "Fixture")
    revision = git("rev-parse", "HEAD")
    setup.require_revision(tmp_path, revision)
    with pytest.raises(SystemExit, match="requires"):
        setup.require_revision(tmp_path, "0" * 40)
    source.write_text("value = 2\n")
    with pytest.raises(subprocess.CalledProcessError):
        setup.require_revision(tmp_path, revision)


def test_package_drift(tmp_path, monkeypatch):
    lock = tmp_path / "requirements.txt"
    lock.write_text("torch==2.4.1\n")
    monkeypatch.setattr(setup, "REQUIREMENTS", lock)
    monkeypatch.setattr(setup.metadata, "version", lambda name: "2.6.0")
    with pytest.raises(SystemExit, match="torch==2.4.1"):
        setup.check_packages(tmp_path, tmp_path)


def test_archive_verification_precedes_extraction(tmp_path):
    archive = tmp_path / "example.zip"
    target = tmp_path / "assets"
    with ZipFile(archive, "w") as data:
        data.writestr("example/asset", b"sample")
    with pytest.raises(SystemExit, match="Checksum"):
        setup.unpack(archive, "0" * 64, target)
    assert not target.exists()
    setup.unpack(archive, hashlib.sha256(archive.read_bytes()).hexdigest(), target)
    assert (target / "example/asset").read_bytes() == b"sample"


def test_simulator_adjustments_are_idempotent(tmp_path, monkeypatch):
    monkeypatch.setattr(setup.sys, "prefix", str(tmp_path))
    site = tmp_path / "lib/python3.10/site-packages"
    loader = site / "sapien/wrapper/urdf_loader.py"
    planner = site / "mplib/planner.py"
    loader.parent.mkdir(parents=True)
    planner.parent.mkdir(parents=True)
    loader.write_text('with open(urdf_file, "r") as f:\n    pass\n')
    planner.write_text(
        "if np.linalg.norm(delta_twist) < 1e-4 or collide or not within_joint_limit:\n    pass\n"
    )
    with pytest.raises(SystemExit, match="Missing simulator adjustment"):
        setup.simulator_patches(False)
    setup.simulator_patches(True)
    setup.simulator_patches(True)
    setup.simulator_patches(False)
    assert loader.read_text().count('encoding="utf-8"') == 1
    assert "1e-4 or not within_joint_limit:" in planner.read_text()


def test_eval_dependencies_are_pinned():
    rows = setup.REQUIREMENTS.read_text().splitlines()
    packages = dict(row.split("==") for row in rows if row and not row.startswith("#"))
    assert packages["torch"] == "2.4.1"
    assert packages["sapien"] == "3.0.0b1"
    assert packages["opencv-python"] == packages["opencv-python-headless"] == "4.10.0.84"
    assert packages["warp-lang"] == "1.12.0"


def test_both_robot_paths_must_match_the_checkout(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "SIM", tmp_path)
    directory = tmp_path / "assets/embodiments/aloha-agilex"
    directory.mkdir(parents=True)
    for side in ("left", "right"):
        (directory / f"curobo_{side}_tmp.yml").write_text("path: ${ASSETS_PATH}/robot")
        (directory / f"curobo_{side}.yml").write_text(f"path: {tmp_path}/robot")
    setup.check_robot_paths()
    (directory / "curobo_right.yml").write_text("path: /old/robot")
    with pytest.raises(SystemExit, match="curobo_right.yml"):
        setup.check_robot_paths()
