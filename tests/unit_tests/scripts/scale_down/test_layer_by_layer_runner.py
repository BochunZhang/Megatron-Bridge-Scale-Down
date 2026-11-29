import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest


_RUNNER = Path(__file__).resolve().parents[4] / "examples/scale-down/02-layer-by-layer/02-implement/run_tests.sh"
_CASES = {
    "01-gpu-reference": ("-", "base"),
    "02-cpu-greedy": ("01-gpu-reference", "base"),
    "03-nvme-activation": ("02-cpu-greedy", "nvme"),
    "04-rdma-activation": ("02-cpu-greedy", "rdma"),
    "05-rdma-optimizer": ("04-rdma-activation", "rdma"),
    "06-independent": ("-", "base"),
}
_FAKE_CASE = r"""
set -euo pipefail
name="$1"; reference="$2"; requirement="$3"; shift 3
target=""
profile=nsys
mode=run
while (( $# )); do
    case "$1" in
        --requirement) printf '%s\n' "$requirement"; exit 0;;
        --reference) printf '%s\n' "$reference"; exit 0;;
        --print-result-dir) mode=result; shift;;
        --dry-run) mode=dry; shift;;
        --output-dir) target="$2"; shift 2;;
        --profile) profile="$2"; shift 2;;
        --nvme-dir|--rdma-rendezvous) shift 2;;
        --with-rdma) shift;;
        *) exit 2;;
    esac
done
target="$target/$name/model_fixture-profile_$profile/node0"
case "$mode" in
    result) printf '%s\n' "$target"; exit 0;;
    dry) printf 'Dry case %s\n' "$name"; exit 0;;
esac
printf 'Output from %s\n' "$name"
if [[ "${CASE_FAIL_BEFORE:-}" == "$name" ]]; then
    exit 17
fi
mkdir -p -- "$target"
if [[ "${CASE_FAIL_AFTER:-}" == "$name" ]]; then
    printf 'status=18\n' >"$target/run_info.txt"
    exit 18
fi
if [[ "${CASE_HOLD:-}" == "$name" ]]; then
    touch -- "$target/started"
    exec sleep 60
fi
printf 'status=0\n' >"$target/run_info.txt"
touch -- "$target/case_passed"
"""


@pytest.fixture
def runner(tmp_path):
    runner = tmp_path / _RUNNER.name
    shutil.copyfile(_RUNNER, runner)
    (tmp_path / "fake.sh").write_text(_FAKE_CASE, encoding="utf-8")
    for name, (reference, requirement) in _CASES.items():
        (tmp_path / f"{name}.sh").write_text(
            f'exec bash "$(dirname "$0")/fake.sh" {name} {reference} {requirement} "$@"\n',
            encoding="utf-8",
        )
    output = tmp_path / "results with spaces"
    env = {**os.environ, "PYTHON": sys.executable, "TZ": "America/Los_Angeles"}
    env.pop("NVME_PATH", None)

    def command(*args):
        return ["bash", str(runner), "--output-dir", str(output), "--profile", "none", *args]

    return command, env, output


@pytest.mark.unit
def test_selects_ordered_references_without_writes_in_dry_run(runner):
    command, env, output = runner
    run = subprocess.run(
        command("--case", "06", "--case", "cpu-greedy", "--dry-run"),
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert re.findall(r"^Dry case (.+)$", run.stdout, re.M) == [
        "01-gpu-reference",
        "02-cpu-greedy",
        "06-independent",
    ]
    assert not output.exists()


@pytest.mark.unit
def test_reuses_passing_cases_per_model_configuration(runner):
    command, env, results = runner
    flags = ("--case", "02-cpu-greedy")
    subprocess.run(command(*flags), env=env, check=True, capture_output=True, text=True)
    again = subprocess.run(command(*flags), env=env, check=True, capture_output=True, text=True)
    assert again.stdout.count("Skip completed:") == 2
    case = results / "02-cpu-greedy"
    assert (case / "model_fixture-profile_none/node0/launcher.log").read_text() == "Output from 02-cpu-greedy\n"
    profile = subprocess.run(
        command(*flags, "--profile", "nsys"),
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Running 02-cpu-greedy" in profile.stdout
    assert (case / "model_fixture-profile_nsys/node0/case_passed").is_file()


@pytest.mark.unit
def test_failures_archive_with_hong_kong_timestamp_and_next_run_retries(runner):
    command, env, results = runner
    first = subprocess.run(
        command("--case", "02", "--case", "06"),
        env={**env, "CASE_FAIL_BEFORE": "01-gpu-reference", "CASE_FAIL_AFTER": "06-independent"},
        capture_output=True,
        text=True,
    )
    assert first.returncode == 1
    assert "Blocked 02-cpu-greedy" in first.stderr
    assert not (results / "01-gpu-reference/model_fixture-profile_none").exists()
    for case, status in (("01-gpu-reference", 17), ("06-independent", 18)):
        (archive,) = (results / case).glob("model_fixture-profile_none-fail-*")
        stamp = archive.name.removeprefix("model_fixture-profile_none-fail-")
        assert re.fullmatch(r"\d{6}-\d{6}", stamp)
        now = datetime.now(ZoneInfo("Asia/Hong_Kong")).replace(tzinfo=None)
        assert abs(now - datetime.strptime(stamp, "%y%m%d-%H%M%S")) < timedelta(minutes=1)
        assert (archive / "node0/runner_status.txt").read_text() == f"status={status}\n"
        assert (archive / "node0/launcher.log").read_text() == f"Output from {case}\n"
    subprocess.run(command("--case", "02", "--case", "06"), env=env, check=True, capture_output=True, text=True)
    for case in ("01-gpu-reference", "02-cpu-greedy", "06-independent"):
        assert (results / case / "model_fixture-profile_none/node0/case_passed").is_file()


@pytest.mark.unit
def test_preserves_incomplete_result_and_log_with_different_archive_names(runner):
    command, env, results = runner
    case = results / "06-independent"
    model = case / "model_fixture-profile_none"
    target = model / "node0"
    target.mkdir(parents=True)
    (target / "run_info.txt").write_text("status=0\n")
    pending = model.with_name(f"{model.name}.launcher.pending")
    pending.write_text("Older interrupted output\n")
    retry = subprocess.run(
        command("--case", "06"),
        env={**env, "CASE_FAIL_BEFORE": case.name},
        capture_output=True,
        text=True,
    )
    assert retry.returncode == 1
    archives = sorted(case.glob(f"{model.name}-fail-*"))
    assert len(archives) == 2
    assert (archives[0] / "node0/launcher.log").read_text() == "Older interrupted output\n"
    assert (archives[1] / "node0/runner_status.txt").read_text() == "status=17\n"


@pytest.mark.unit
def test_external_rdma_reserves_one_case_and_filters_optional_default_cases(runner):
    command, env, _ = runner
    default = subprocess.run(command("--dry-run"), env=env, check=True, capture_output=True, text=True)
    assert "nvme-activation" not in default.stdout
    assert "rdma-activation" not in default.stdout
    one = subprocess.run(
        command("--case", "04", "--rdma-rendezvous", "/shared/storage", "--dry-run"),
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Dry case 04-rdma-activation" in one.stdout
    two = subprocess.run(
        command("--case", "05", "--rdma-rendezvous", "/shared/storage", "--dry-run"),
        env=env,
        capture_output=True,
        text=True,
    )
    assert two.returncode == 2
    assert "exactly one selected RDMA case" in two.stderr


@pytest.mark.unit
def test_active_case_is_locked_and_sigterm_archives_the_interrupted_run(runner):
    command, env, results = runner
    case = results / "06-independent"
    model = case / "model_fixture-profile_none"
    target = model / "node0"
    flags = ("--case", case.name)
    active = subprocess.Popen(
        command(*flags), env={**env, "CASE_HOLD": case.name}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    )
    try:
        deadline = time.monotonic() + 10
        while not (target / "started").is_file() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert (target / "started").is_file()
        concurrent = subprocess.run(command(*flags), env=env, timeout=5, capture_output=True, text=True)
        assert concurrent.returncode == 1
        assert "Already running:" in concurrent.stderr
        assert (target / "started").is_file()
    finally:
        active.terminate()
        active.communicate(timeout=15)
    assert active.returncode == 143
    (archive,) = case.glob(f"{model.name}-fail-*")
    assert (archive / "node0/started").is_file()
    assert (archive / "node0/runner_status.txt").read_text() == "status=143\n"
    subprocess.run(command(*flags), env=env, check=True, capture_output=True, text=True)
    assert (target / "case_passed").is_file()
