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
