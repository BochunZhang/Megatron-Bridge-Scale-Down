# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check per-CTA Nvtxt projection and reject invalid clock and queue data."""

import sqlite3

import pytest

from install.multimem_to_nvtxt import KERNEL, convert


AG = "ncclSymkRun_AllGather_STMC"
RS = "ncclSymkRun_ReduceScatter_LDMC"


@pytest.fixture
def trace():
    db = sqlite3.connect(":memory:")
    db.executescript("""
        CREATE TABLE TIME_DOMAIN(timeDomainUuid,clockName);
        INSERT INTO TIME_DOMAIN VALUES ('gpu','HwPtimer'),('session','SessionNs');
        CREATE TABLE TIME_SYNCHRONIZATION(sourceTimeDomainUuid,targetTimeDomainUuid,sourceTimestamp,targetTimestamp,rateRatio);
        INSERT INTO TIME_SYNCHRONIZATION VALUES ('gpu','session',1700000000000000000,0,1.0);
        CREATE TABLE TARGET_INFO_GPU(id,uuid);
        INSERT INTO TARGET_INFO_GPU VALUES (0,'GPU');
        CREATE TABLE StringIds(id,value);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(deviceId,demangledName,start,end,gridX);
        INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (0,1,5,90,2);
    """)
    db.execute("INSERT INTO StringIds VALUES (1,?)", (KERNEL,))
    rows = []
    for ticket, name in enumerate((RS, RS, AG, AG), 1):
        for cta in range(2):
            start = 1700000000000000000 + ticket * 16 + cta
            rows.append(
                dict(
                    gpu_uuid="gpu",
                    rank="0",
                    launch_id="0",
                    ticket=str(ticket),
                    cta=str(cta),
                    sm=str(7 + cta),
                    start=str(start),
                    end=str(start + 9),
                    name=name,
                    dtype="9",
                    op="0",
                )
            )
    yield db, rows
    db.close()


def test_labels_are_gpu_task_intervals(trace):
    db, rows = trace
    text = convert(db, reversed(rows))
    assert text.count("RangeStartEnd, ") == 9
    assert text.count(RS) == text.count(AG) == 4
    assert 'RangeStartEnd, 16, 25, 1000, 0xFF187CB0, "ncclSymkRun_ReduceScatter_LDMC"' in text
    assert 'RangeStartEnd, 65, 74, 1001, 0xFF11805C, "ncclSymkRun_AllGather_STMC"' in text


def test_fp8_and_bf16_ag_keep_their_own_intervals(trace):
    db, rows = trace
    for row in rows:
        if row["name"] == AG:
            row["label"] = "FSDP AG bwd prefetch L5"
            row["dtype"] = "1" if row["ticket"] == "3" else "9"
    text = convert(db, reversed(rows), training_dtype="fp8-linear-fp8-dpa")
    assert f'RangeStartEnd, 48, 57, 1000, 0xFF11805C, "FP8 AllGather / {AG}"' in text
    assert f'RangeStartEnd, 65, 74, 1001, 0xFFE58C16, "BF16 AllGather / {AG}"' in text
    assert text.count("FP8 AllGather") == text.count("BF16 AllGather") == 2
    assert text.count(f'"{RS}"') == 4
    assert "FP8 AllGather" not in convert(db, rows, training_dtype="nvfp4")
    assert "FP8 AllGather" not in convert(db, rows)


@pytest.mark.parametrize("dtype,precision", [("9", "BF16"), ("10", "FP8 E4M3"), ("11", "FP8 E5M2")])
def test_ag_uses_task_dtype(trace, dtype, precision):
    db, rows = trace
    for row in rows:
        if row["name"] == AG:
            row["dtype"] = dtype
    text = convert(db, rows, training_dtype="bf16")
    assert text.count(f'"{precision} AllGather / {AG}"') == 4


def test_disagreeing_ag_metadata_is_rejected(trace):
    db, rows = trace
    rows[-1]["label"] = "FSDP AG fwd L0"
    with pytest.raises(ValueError, match="CTAs disagree"):
        convert(db, rows, training_dtype="fp8-linear-fp8-dpa")


@pytest.mark.parametrize(
    "problem", ["overlap", "missing", "duplicate", "wrong_gpu", "clock", "bounds", "name", "ticket"]
)
def test_reject_ambiguous_intervals(trace, problem):
    db, rows = trace
    if problem == "overlap":
        rows[2]["start"] = rows[0]["end"]
    elif problem == "missing":
        rows.pop()
    elif problem == "duplicate":
        rows.append(rows[-1])
    elif problem == "wrong_gpu":
        rows[0]["gpu_uuid"] = "wrong"
    elif problem == "clock":
        db.execute("DELETE FROM TIME_SYNCHRONIZATION")
    elif problem == "bounds":
        rows[-1]["end"] = "1700000000000000091"
    elif problem == "ticket":
        del rows[2:4]
    else:
        rows[0]["name"] = "invalid"
    with pytest.raises(ValueError):
        convert(db, rows)


@pytest.mark.parametrize("shared_sms", [False, True])
def test_disjoint_cta_sets_can_overlap(trace, shared_sms):
    db, rows = trace
    db.execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET gridX=4")
    for row in rows[4:]:
        row["cta"] = str(int(row["cta"]) + 2)
        if not shared_sms:
            row["sm"] = str(int(row["sm"]) + 2)
        for col in ("start", "end"):
            row[col] = str(int(row[col]) - 32)
    result = convert(db, rows)
    assert f'16, 25, 1000, 0xFF187CB0, "{RS}"' in result
    assert f'16, 25, 1002, 0xFF11805C, "{AG}"' in result
    rows[4]["cta"] = "0"
    with pytest.raises(ValueError):
        convert(db, rows)


def test_six_ctas_are_shared_by_serial_rs_and_ag(trace):
    db, rows = trace
    db.execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET gridX=6")
    six = [dict(row, cta=str(i), sm=str(7 + i)) for row in rows[::2] for i in range(6)]
    text = convert(db, six)
    assert text.count(RS) == text.count(AG) == 12
