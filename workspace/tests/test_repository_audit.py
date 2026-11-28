import os
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def experiment_python_source() -> str:
    """Return all experiment Python source, including nested modules."""
    return "\n".join(
        path.read_text(encoding="utf-8")
        for path in sorted((ROOT / "workspace" / "experiment").rglob("*.py"))
    )


def read_replay_source() -> str:
    return (ROOT / "workspace" / "experiment" / "replay.py").read_text(encoding="utf-8")


class RepositoryAuditTests(unittest.TestCase):
    def test_experiment_source_does_not_import_legacy_tailguard_repository(self):
        source = experiment_python_source()
        self.assertNotIn("/resource/TailGuardKV", source)
        self.assertNotIn("from TailGuardKV", source)
        self.assertNotIn("import TailGuardKV", source)

    def test_replay_source_has_no_per_mib_cost_fallback_constants(self):
        source = read_replay_source()
        for constant in (
            "RESTORE_MS_PER_MIB",
            "RECOMPUTE_MS_PER_MIB",
            "QUEUE_MS_PER_MIB",
        ):
            self.assertNotIn(constant, source)

    def test_git_index_contains_no_assets_results_secrets_or_legacy_outputs(self):
        result = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
            cwd=ROOT, check=True, capture_output=True
        )
        tracked = [item.decode("utf-8") for item in result.stdout.split(b"\0") if item]
        forbidden_parts = ("data/", "results/", "secrets/", "out-", "backup", "备份")
        leaked = [
            path for path in tracked
            if (
                any(part in path for part in forbidden_parts)
                or any(part in {"secrets", "credentials"} for part in path.split("/"))
                or (Path(path).name.startswith(".env.") and Path(path).name != ".env.example")
                or Path(path).name in {".env", "id_rsa", "id_ed25519"}
                or Path(path).suffix.lower() in {
                    ".pem", ".key", ".safetensors", ".gguf", ".pt", ".pth", ".bin", ".onnx", ".engine"
                }
            )
            and path not in {"data/.gitkeep", "results/.gitkeep"}
        ]
        self.assertEqual(leaked, [])

    def test_audit_includes_untracked_source_files(self):
        result = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
            cwd=ROOT, check=True, capture_output=True
        )
        paths = {item.decode("utf-8") for item in result.stdout.split(b"\0") if item}
        self.assertIn("workspace/experiment/track_b.py", paths)
        self.assertIn("workspace/experiment/prepare/download_assets.py", paths)

    def test_readme_documents_asset_build_smoke_and_rotation_commands(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        for command in (
            "download_assets",
            "docker compose build asset-prep",
            "./scripts/build_track_a.sh",
            "./scripts/build_track_b.sh",
            "--check-smoke",
            "docker image rm",
        ):
            self.assertIn(command, readme)

    def test_compose_and_scripts_keep_track_images_opt_in_and_serial(self):
        compose = (ROOT / "compose.yaml").read_text(encoding="utf-8")
        self.assertIn('profiles: ["track-a"]', compose)
        self.assertIn('profiles: ["track-b"]', compose)
        self.assertIn('profiles: ["assets"]', compose)
        self.assertIn("./data:/data:rw", compose)
        self.assertIn("./data:/data:ro", compose)
        self.assertIn("docker compose up -d dev", (ROOT / "scripts/up.sh").read_text())
        rebuild = (ROOT / "scripts/rebuild.sh").read_text()
        self.assertIn("docker compose build dev", rebuild)
        self.assertNotIn("docker compose build\n", rebuild)

    def test_build_scripts_do_not_require_removing_the_other_track_image(self):
        with tempfile.TemporaryDirectory() as directory:
            temp_root = Path(directory)
            bin_dir = temp_root / "bin"
            bin_dir.mkdir()
            docker_stub = bin_dir / "docker"
            docker_stub.write_text(
                "#!/bin/sh\n"
                "if [ \"$1\" = image ]; then\n"
                "  for arg in \"$@\"; do [ \"$arg\" = \"$MOCK_PRESENT_IMAGE\" ] && exit 0; done\n"
                "  exit 0\n"
                "fi\n"
                "if [ \"$1\" = compose ]; then touch \"$MOCK_BUILD_MARKER\"; fi\n",
                encoding="utf-8",
            )
            with docker_stub.open("a") as handle:
                handle.write('if [ "$1" = info ]; then echo /tmp; fi\n')
            df_stub = bin_dir / "df"
            df_stub.write_text("#!/bin/sh\nprintf 'Filesystem 1024-blocks Used Available Capacity Mounted on\nmock 200000000 0 200000000 0%% /\n'\n")
            df_stub.chmod(0o755)
            docker_stub.chmod(0o755)
            for script, opposing_image in (
                ("build_track_a.sh", "tailguard-experiment:track-b"),
                ("build_track_b.sh", "tailguard-experiment:track-a"),
            ):
                marker = temp_root / f"{script}.built"
                environment = {
                    **os.environ,
                    "PATH": f"{bin_dir}:{os.environ['PATH']}",
                    "BUILD_LOCK_DIR": str(temp_root / f"{script}.lock"),
                    "MOCK_PRESENT_IMAGE": opposing_image,
                    "MOCK_BUILD_MARKER": str(marker),
                    "TRACK_A_CACHE_ROOT": str(temp_root),
                    "TRACK_B_CACHE_ROOT": str(temp_root),
                }
                result = subprocess.run(
                    ["bash", str(ROOT / "scripts" / script)],
                    cwd=ROOT, env=environment, capture_output=True, text=True,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertTrue(marker.exists())
                lock_dir = Path(environment["BUILD_LOCK_DIR"])
                lock_dir.mkdir()
                marker.unlink()
                unlocked_environment = {**environment, "MOCK_PRESENT_IMAGE": ""}
                locked = subprocess.run(
                    ["bash", str(ROOT / "scripts" / script)],
                    cwd=ROOT, env=unlocked_environment, capture_output=True, text=True,
                )
                self.assertNotEqual(locked.returncode, 0, locked.stdout + locked.stderr)
                self.assertFalse(marker.exists())
                lock_dir.rmdir()

