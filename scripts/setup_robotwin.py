"""Install or check the isolated RoboTwin RGB evaluation environment."""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
SIM = ROOT / "third_party/RoboTwin"
REQUIREMENTS = Path(__file__).with_name("robotwin-requirements.txt")
ROBOTWIN = "ea8b21121ebb3cd201ff5b3fe361944ac94eda3f"
CLIENT = "3ce0f7d5a1b78f9ef12c6c9d99f5ca2010a3fe10"
CUROBO = "d64c4b005459db10c5dd867d8b30a87d5bda9bdb"
ASSETS = "3dc3b798668feb99ac61cc9086d84cbcc3d79186"
ARCHIVES = {
    "embodiments.zip": "85ffeff55a5066def5931224a85cfa3f8abaa1fbf779bd17789a7fb3f85bc789",
    "objects.zip": "6aa56b3cf1e1064f7c809308144da36b00815f8b137fef2d7e4de856f8becf27",
    "background_texture.zip": "54ede0fb5b783e0faa2bc98720d3affd6ca3bb9280b225b48c1aafaf31473070",
}


def require_revision(path, expected):
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()
    if actual != expected:
        raise SystemExit(f"{path.name} requires {expected}, found {actual}")
    subprocess.run(
        ["git", "diff", "--exit-code", "--ignore-submodules=all", "HEAD"], cwd=path, check=True
    )
    print(f"{path.name} {actual}")


def prepare_sources(client, planner):
    # The upstream installer follows a moving branch. Fetch the recorded commit directly.
    if not (client / ".git").exists():
        subprocess.run(
            ["git", "submodule", "update", "--init", "--depth", "1"], cwd=SIM, check=True
        )
    subprocess.run(["git", "fetch", "--depth=1", "origin", CLIENT], cwd=client, check=True)
    subprocess.run(["git", "checkout", "--detach", CLIENT], cwd=client, check=True)
    if not planner.exists():
        subprocess.run(
            [
                "git",
                "clone",
                "--depth=1",
                "--branch",
                "v0.7.8",
                "https://github.com/NVlabs/curobo.git",
                planner,
            ],
            check=True,
        )


def install(client, planner):
    pip = ["uv", "pip", "install", "--python", sys.executable, "--link-mode", "copy"]
    subprocess.run([*pip, "-r", REQUIREMENTS], check=True)
    subprocess.run(
        [*pip, "--no-build-isolation", "--no-deps", "-e", client, "-e", planner], check=True
    )


def check_packages(client, planner):
    for requirement in REQUIREMENTS.read_text().splitlines():
        if not requirement or requirement.startswith("#"):
            continue
        package, expected = requirement.split("==")
        actual = metadata.version(package)
        if actual != expected:
            raise SystemExit(f"Expected {requirement}, found {actual}")
    for name, source in [(client.name, client), ("nvidia-curobo", planner)]:
        recording = metadata.distribution(name).read_text("direct_url.json")
        origin = json.loads(recording) if recording else {}
        if origin.get("url") != source.resolve().as_uri() or not origin.get("dir_info", {}).get(
            "editable"
        ):
            raise SystemExit(f"Expected editable {name} from {source}")
    subprocess.run(["uv", "pip", "check", "--python", sys.executable], check=True)


def simulator_patches(apply):
    # Match the two package edits in the pinned simulator's scripts/_install.sh.
    site = Path(sys.prefix) / "lib/python3.10/site-packages"
    for file, before, after in [
        ("sapien/wrapper/urdf_loader.py", '"r") as', '"r", encoding="utf-8") as'),
        (
            "mplib/planner.py",
            "1e-4 or collide or not within_joint_limit:",
            "1e-4 or not within_joint_limit:",
        ),
    ]:
        path = site / file
        content = path.read_text()
        if apply and before in content:
            # Replace the file so even a hard-linked wheel cache remains untouched.
            replacement = path.with_suffix(".py.new")
            replacement.write_text(content.replace(before, after))
            replacement.replace(path)
            content = path.read_text()
        if before in content or after not in content:
            raise SystemExit(f"Missing simulator adjustment in {path}")


def unpack(archive, expected, target):
    digest = hashlib.sha256()
    with archive.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise SystemExit(f"Checksum mismatch for {archive.name}")
    with ZipFile(archive) as data:
        data.extractall(target)


def check_robot_paths():
    # The upstream configurator logs individual write failures but can still exit zero.
    robot = SIM / "assets/embodiments/aloha-agilex"
    for side in ("left", "right"):
        template = (robot / f"curobo_{side}_tmp.yml").read_text()
        config = robot / f"curobo_{side}.yml"
        if not config.is_file() or config.read_text() != template.replace(
            "${ASSETS_PATH}", str(SIM)
        ):
            raise SystemExit(f"Missing or stale {config}. Rerun setup with --assets.")


def download_assets():
    from huggingface_hub import hf_hub_download

    for name, expected in ARCHIVES.items():
        archive = hf_hub_download(
            repo_id="TianxingChen/RoboTwin2.0", filename=name, revision=ASSETS, repo_type="dataset"
        )
        unpack(Path(archive), expected, SIM / "assets")
    subprocess.run(
        [sys.executable, "scripts/update_embodiment_config_path.py"], cwd=SIM, check=True
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check", action="store_true", help="Check installed revisions and dependencies."
    )
    mode.add_argument(
        "--assets", action="store_true", help="Download and verify the three simulator archives."
    )
    args = parser.parse_args()
    if (
        platform.python_version() != "3.10.19"
        or Path(sys.prefix).resolve() != ROOT / ".venv-robotwin"
    ):
        parser.error("Run with .venv-robotwin/bin/python (Python 3.10.19).")

    require_revision(SIM, ROBOTWIN)
    # This release of RoboTwin has a single nested policy client.
    _, relative = subprocess.check_output(
        ["git", "config", "-f", ".gitmodules", "--get-regexp", r"^submodule\..*\.path$"],
        text=True,
        cwd=SIM,
    ).split()
    client, planner = SIM / relative, SIM / "envs/curobo"
    setup = not (args.check or args.assets)
    if setup:
        prepare_sources(client, planner)
    require_revision(client, CLIENT)
    require_revision(planner, CUROBO)
    if setup:
        install(client, planner)
    check_packages(client, planner)
    simulator_patches(setup)
    if args.assets:
        download_assets()
    if args.assets or (args.check and (SIM / "assets/embodiments").exists()):
        check_robot_paths()


if __name__ == "__main__":
    main()
