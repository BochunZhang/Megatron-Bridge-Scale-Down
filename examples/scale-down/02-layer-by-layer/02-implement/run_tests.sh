#!/usr/bin/env bash
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LC_COLLATE=C

usage() {
    cat <<'HELP'
Usage: run_tests.sh [--case NN|NAME ...] [OPTIONS]

Run numbered cases in order, including the references they need. Completed
result directories are reused. Failures are saved with a Hong Kong timestamp.
Each case defaults to 8 layers, 4096 tokens and 10 optimizer steps.
The full-width throughput cases 27 and 28 run only when selected explicitly.

  --case NN|NAME          Select a case by number or name; repeat to select more
  --list                  Show numbered cases and storage requirements
  --output-dir DIR        Result root (default: results/02-layer-by-layer/02-implement)
  --profile nsys|none     Capture Nsight Systems at step 7 (zero-based) by default
  --nvme-dir DIR          Include local NVMe cases (or set NVME_PATH)
  --with-rdma             Include RDMA cases with four local storage GPUs
  --rdma-rendezvous DIR   Use an external storage tray for one selected RDMA case
  --dry-run               Show commands without executing cases or writing results

Other training options are forwarded to the case launchers.
HELP
}

fail() { printf '%s\n' "$*" >&2; exit 2; }

need_value() {
    [[ -n "${2:-}" && "$2" != --* ]] || fail "Missing value for $1"
}

requested=()
forwarded=()
dry_run=false
list_cases=false
local_nvme="${NVME_PATH:-}"
local_rdma=false
external_rdma=false
while (( $# )); do
    case "$1" in
        --case) need_value "$@"; requested+=("$2"); shift 2;;
        --list) list_cases=true; shift;;
        --dry-run) dry_run=true; shift;;
        --nvme|--nvme-dir|--nvme-path)
            need_value "$@"
            local_nvme="$2"
            forwarded+=("$1" "$2")
            shift 2;;
        --with-rdma) local_rdma=true; forwarded+=("$1"); shift;;
        --rdma-rendezvous)
            need_value "$@"
            external_rdma=true
            forwarded+=("$1" "$2")
            shift 2;;
        -h|--help) usage; exit 0;;
        *) forwarded+=("$1"); shift;;
    esac
done
[[ "$local_rdma" == false || "$external_rdma" == false ]] ||
    fail "--with-rdma and --rdma-rendezvous are mutually exclusive"

shopt -s nullglob
scripts=("$script_dir"/[0-9][0-9]-*.sh)
shopt -u nullglob
[[ -n "${scripts[0]:-}" ]] || fail "No numbered cases found in $script_dir"

names=()
requirements=()
references=()
selected=()
targets=()

for script in "${scripts[@]}"; do
    name="${script##*/}"
    names+=("${name%.sh}")
    requirement="$(bash "$script" --requirement)" || fail "Cannot read storage requirement for $name"
    case "$requirement" in base|nvme|rdma|benchmark) ;; *) fail "Invalid storage requirement for $name";; esac
    requirements+=("$requirement")
    selected+=(false)
done

case_index() {
    local selector="${1%.sh}" name match="" index
    for ((index=0; index < ${#names[@]}; index++)); do
        name="${names[index]}"
        if [[ "$selector" == "$name" || "$selector" == "${name%%-*}" || "$selector" == "${name#*-}" ]]; then
            [[ -z "$match" ]] || fail "Ambiguous case: $1"
            match="$index"
        fi
    done
    [[ -n "$match" ]] || fail "Unknown case: $1"
    printf '%s\n' "$match"
}

for ((index=0; index < ${#names[@]}; index++)); do
    reference="$(bash "${scripts[index]}" --reference)" || fail "Cannot read reference for ${names[index]}"
    if [[ "$reference" == - ]]; then
        references+=(-1)
    else
        ref_index="$(case_index "$reference")" || exit $?
        (( ref_index < index )) || fail "Reference $reference must precede ${names[index]}"
        references+=("$ref_index")
    fi
    if [[ "$list_cases" == true ]]; then
        printf '%s\t%s\t%s\n' "${names[index]}" "${requirements[index]}" "$reference"
    fi
done
[[ "$list_cases" == false ]] || exit 0

include_case() {
    local index="$1"
    while (( index >= 0 )); do
        selected[index]=true
        index="${references[index]}"
    done
}

if [[ -n "${requested[0]:-}" ]]; then
    for selector in "${requested[@]}"; do
        index="$(case_index "$selector")" || exit $?
        include_case "$index"
    done
else
    if [[ "$external_rdma" == true ]]; then
        fail "--rdma-rendezvous requires one explicit RDMA --case"
    fi
    for ((index=0; index < ${#names[@]}; index++)); do
        case "${requirements[index]}" in
            base) include_case "$index";;
            nvme) if [[ -n "$local_nvme" ]]; then include_case "$index"; fi;;
            rdma) if [[ "$local_rdma" == true ]]; then include_case "$index"; fi;;
        esac
    done
fi

rdma_count=0
benchmark_index=""
selected_count=0
for ((index=0; index < ${#names[@]}; index++)); do
    if [[ "${selected[index]}" != true ]]; then
        continue
    fi
    selected_count=$((selected_count + 1))
    case "${requirements[index]}" in
        benchmark) benchmark_index="$index";;
        nvme) [[ -n "$local_nvme" ]] || fail "${names[index]} requires --nvme-dir or NVME_PATH";;
        rdma)
            [[ "$local_rdma" == true || "$external_rdma" == true ]] ||
                fail "${names[index]} requires --with-rdma or --rdma-rendezvous"
            rdma_count=$((rdma_count + 1));;
    esac
    if ! target="$(bash "${scripts[index]}" --print-result-dir ${forwarded[@]+"${forwarded[@]}"})"; then
        fail "Cannot resolve a result directory for ${names[index]}"
    fi
    [[ "$target" == /*/"${names[index]}"/model_*/node[0-9]* && "$target" != *$'\n'* ]] ||
        fail "Invalid result directory for ${names[index]}: $target"
    [[ "${requirements[index]}" == benchmark || "$target" == */node0 ]] ||
        fail "Single-node case ${names[index]} must write to node0."
    targets[index]="$target"
done
if [[ "$external_rdma" == true ]] && (( rdma_count != 1 )); then
    fail "--rdma-rendezvous serves exactly one selected RDMA case"
fi
if [[ "$dry_run" == true ]]; then
    for ((index=0; index < ${#names[@]}; index++)); do
        if [[ "${selected[index]}" == true ]]; then
            printf '[%s] %s\n' "${names[index]}" "${targets[index]}"
            bash "${scripts[index]}" --dry-run ${forwarded[@]+"${forwarded[@]}"}
        fi
    done
    exit 0
fi
if [[ -n "$benchmark_index" ]]; then
    (( selected_count == 1 )) || fail "Run one throughput case at a time on its requested topology."
    # Every tray must enter the same fresh rendezvous. Per-case caching and
    # moving the common model directory would race with sibling trays.
    exec bash "${scripts[benchmark_index]}" ${forwarded[@]+"${forwarded[@]}"}
fi

completed() {
    local target="$1"
    [[ -d "$target" && ! -L "$target" && ! -L "${target%/*}" && -f "$target/case_passed" ]] &&
        grep -qx 'status=0' "$target/run_info.txt" 2>/dev/null
}

retain_log() {
    local pending="$1" target="$2" log="$2/launcher.log"
    if [[ -f "$pending" ]]; then
        # A terminated runner can leave a completed result plus a pending log.
        if [[ -e "$log" || -L "$log" ]]; then
            log="$(mktemp "$target/recovered-launcher-log.XXXXXX")"
        fi
        mv -- "$pending" "$log"
    fi
}

archive_failure() {
    local pending="$2" status="$3" model_dir="${1%/*}" archive
    while :; do
        archive="$model_dir-fail-$(TZ=Asia/Hong_Kong date +%y%m%d-%H%M%S)"
        if [[ ! -e "$archive" && ! -L "$archive" ]]; then break; fi
        sleep 1
    done
    if [[ -d "$model_dir" && ! -L "$model_dir" ]]; then
        mv -- "$model_dir" "$archive"
    else
        mkdir -- "$archive"
        if [[ -e "$model_dir" || -L "$model_dir" ]]; then
            mv -- "$model_dir" "$archive/result-path"
        fi
    fi
    mkdir -p -- "$archive/node0"
    retain_log "$pending" "$archive/node0"
    printf 'status=%s\n' "$status" >"$archive/node0/runner_status.txt"
    printf 'Archived incomplete or failed result: %s\n' "$archive" >&2
}

claim_target() {
    # The lock belongs to the open file description, so both the runner and
    # its active children release it automatically when they stop.
    if command -v flock >/dev/null 2>&1; then
        flock -n 9
    else
        "${PYTHON:-python3}" -c 'import fcntl; fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)' 2>/dev/null
    fi
}

active_target=""
active_log=""
case_pid=""
tee_pid=""
temporary_dir="$(mktemp -d "${TMPDIR:-/tmp}/layer-by-layer-tests.XXXXXX")"
fifo="$temporary_dir/launch.output"
trap 'rm -f -- "$fifo"; rmdir -- "$temporary_dir"' EXIT
mkfifo -- "$fifo"

terminate() {
    local status="$1" attempts
    trap '' HUP INT TERM
    if [[ -n "$case_pid" ]]; then
        kill -TERM -- "-$case_pid" 2>/dev/null || kill -TERM "$case_pid" 2>/dev/null || true
        for ((attempts=0; attempts<10; attempts++)); do
            if ! kill -0 "$case_pid" 2>/dev/null; then break; fi
            sleep 1
        done
        kill -KILL -- "-$case_pid" 2>/dev/null || true
        wait "$case_pid" 2>/dev/null || true
    fi
    if [[ -n "$tee_pid" ]]; then
        kill -TERM "$tee_pid" 2>/dev/null || true
        wait "$tee_pid" 2>/dev/null || true
    fi
    if [[ -n "$active_target" ]]; then
        if completed "$active_target"; then
            retain_log "$active_log" "$active_target"
        else
            archive_failure "$active_target" "$active_log" "$status"
        fi
    fi
    exit "$status"
}

trap 'terminate 129' HUP
trap 'terminate 130' INT
trap 'terminate 143' TERM

failed=0
for ((index=0; index < ${#names[@]}; index++)); do
    [[ "${selected[index]}" == true ]] || continue
    target="${targets[index]}"
    reference="${references[index]}"
    if (( reference >= 0 )) && ! completed "${targets[reference]}"; then
        printf 'Blocked %s: reference %s has no passing result\n' "${names[index]}" "${names[reference]}" >&2
        failed=1
        continue
    fi
    model_dir="${target%/*}"
    mkdir -p -- "${model_dir%/*}"
    exec 9>>"$model_dir.lock"
    if ! claim_target; then
        printf 'Already running: %s\n' "$target" >&2
        failed=1
        exec 9>&-
        continue
    fi
    pending="$model_dir.launcher.pending"
    if completed "$target"; then
        retain_log "$pending" "$target"
        printf 'Skip completed: %s\n' "$target"
    else
        if [[ -e "$model_dir" || -L "$model_dir" || -f "$pending" ]]; then
            archive_failure "$target" "$pending" 1
        fi
        active_target="$target"
        active_log="$pending"
        printf 'Running %s\n' "${names[index]}"
        tee "$active_log" <"$fifo" &
        tee_pid="$!"
        set -m
        bash "${scripts[index]}" ${forwarded[@]+"${forwarded[@]}"} </dev/null >"$fifo" 2>&1 &
        case_pid="$!"
        set +m

        status=0
        wait "$case_pid" || status="$?"
        case_pid=""
        tee_status=0
        wait "$tee_pid" || tee_status="$?"
        tee_pid=""
        if (( status == 0 && tee_status != 0 )); then status="$tee_status"; fi
        if (( status == 0 )) && completed "$target"; then
            retain_log "$pending" "$target"
        else
            if (( status == 0 )); then
                printf 'Missing passing result for %s\n' "${names[index]}" >&2
                status=1
            fi
            archive_failure "$target" "$pending" "$status"
            failed=1
        fi
        active_target=""
        active_log=""
    fi
    exec 9>&-
done
exit "$failed"
