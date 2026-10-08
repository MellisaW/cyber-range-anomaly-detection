#!/usr/bin/env python3

import sys
from pathlib import Path

import pandas as pd

import numpy as np


REQUIRED_COLUMNS = [
    "ts",
    "id.orig_h",
    "id.resp_h",
    "id.resp_p",
    "duration",
    "orig_bytes",
    "resp_bytes",
    "orig_pkts",
    "resp_pkts",
    "orig_ip_bytes",
    "resp_ip_bytes",
    "ip_proto",
]


def read_zeek_conn_log(conn_log_path):
    fields = None
    records = []

    with open(conn_log_path, "r", encoding="utf-8") as file:
        for line in file:
            line = line.rstrip("\n")

            if line.startswith("#fields"):
                fields = line.split("\t")[1:]
                continue

            if line.startswith("#") or not line.strip():
                continue

            if fields is None:
                raise ValueError("Could not find #fields line in conn.log")

            values = line.split("\t")

            if len(values) != len(fields):
                continue

            records.append(dict(zip(fields, values)))

    if not records:
        raise ValueError("No connection records found in conn.log")

    return pd.DataFrame(records)


def add_scan_window_feature(df, window_seconds=5.0):
    """
    Add the number of distinct destination ports contacted by the same
    source-destination host pair during the preceding 5 seconds,
    including the current connection.
    """

    df = df.copy()

    df["ts"] = pd.to_numeric(df["ts"], errors="coerce")
    df["id.resp_p"] = pd.to_numeric(df["id.resp_p"], errors="coerce")

    df = df.sort_values("ts").reset_index(drop=True)

    scan_feature = pd.Series(0, index=df.index, dtype="int64")

    for (_, _), group in df.groupby(
        ["id.orig_h", "id.resp_h"],
        sort=False,
    ):
        indices = group.index.to_list()

        for position, current_index in enumerate(indices):
            current_time = df.loc[current_index, "ts"]

            window_start = current_time - window_seconds

            window_indices = [
                index
                for index in indices[: position + 1]
                if df.loc[index, "ts"] >= window_start
            ]

            distinct_ports = df.loc[
                window_indices,
                "id.resp_p",
            ].nunique()

            scan_feature.loc[current_index] = distinct_ports

    df["distinct_dst_ports_5s"] = scan_feature

    return df


def build_features(df):
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]

    if missing:
        raise ValueError(
            f"Missing required Zeek fields: {', '.join(missing)}"
        )

    numeric_columns = [
        "ts",
        "id.resp_p",
        "duration",
        "orig_bytes",
        "resp_bytes",
        "orig_pkts",
        "resp_pkts",
        "orig_ip_bytes",
        "resp_ip_bytes",
        "ip_proto",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df["orig_bytes"] = df["orig_bytes"].fillna(0)
    df["resp_bytes"] = df["resp_bytes"].fillna(0)
    df["orig_pkts"] = df["orig_pkts"].fillna(0)
    df["resp_pkts"] = df["resp_pkts"].fillna(0)
    df["orig_ip_bytes"] = df["orig_ip_bytes"].fillna(0)
    df["resp_ip_bytes"] = df["resp_ip_bytes"].fillna(0)
    df["duration"] = df["duration"].fillna(0)

    df = add_scan_window_feature(df)

    df["total_bytes"] = df["orig_bytes"] + df["resp_bytes"]
    df["total_pkts"] = df["orig_pkts"] + df["resp_pkts"]

    df["bytes_per_packet"] = (
        df["total_bytes"] / df["total_pkts"].replace(0, np.nan)
    ).fillna(0)

    df["packets_per_second"] = (
        df["total_pkts"] / df["duration"].replace(0, np.nan)
    ).fillna(0)

    return df[
        [
            "duration",
            "orig_bytes",
            "resp_bytes",
            "orig_pkts",
            "resp_pkts",
            "orig_ip_bytes",
            "resp_ip_bytes",
            "id.resp_p",
            "ip_proto",
            "total_bytes",
            "total_pkts",
            "bytes_per_packet",
            "packets_per_second",
            "distinct_dst_ports_5s",
        ]
    ]


def main():
    if len(sys.argv) != 4:
        print(
            "Usage: python3 zeek_conn_to_features.py "
            "<conn.log> <label> <output.csv>"
        )
        sys.exit(1)

    conn_log_path = Path(sys.argv[1])
    label = sys.argv[2]
    output_csv = Path(sys.argv[3])

    if not conn_log_path.exists():
        print(f"Error: file not found: {conn_log_path}")
        sys.exit(1)

    print(f"Reading Zeek log: {conn_log_path}")

    raw_df = read_zeek_conn_log(conn_log_path)

    print(f"Read {len(raw_df)} connection records.")

    features = build_features(raw_df)

    features.insert(0, "label", label)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(output_csv, index=False)

    print(f"Generated {len(features)} feature records.")
    print(f"Saved to: {output_csv}")
    print("\nFeature columns:")
    print(", ".join(features.columns))


if __name__ == "__main__":
    main()
