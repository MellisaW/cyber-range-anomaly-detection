#!/usr/bin/env python3

import subprocess
import sys
from io import StringIO

import pandas as pd


def read_packets(pcap_path):
    cmd = [
        "tshark",
        "-r", pcap_path,
        "-Y", "ip",
        "-T", "fields",
        "-E", "separator=,",
        "-E", "header=y",
        "-E", "quote=d",
        "-e", "frame.time_epoch",
        "-e", "ip.src",
        "-e", "ip.dst",
        "-e", "ip.proto",
        "-e", "frame.len",
    ]

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=True,
    )

    return pd.read_csv(StringIO(result.stdout))


def build_features(packet_df):
    flows = (
        packet_df.groupby(
            ["ip.src", "ip.dst", "ip.proto"],
            dropna=False
        )
        .agg(
            start_time=("frame.time_epoch", "min"),
            end_time=("frame.time_epoch", "max"),
            total_bytes=("frame.len", "sum"),
            packet_count=("frame.len", "count"),
        )
        .reset_index()
    )

    flows["duration_s"] = (
        flows["end_time"] - flows["start_time"]
    ).round(3)

    return flows[
        [
            "ip.src",
            "ip.dst",
            "ip.proto",
            "duration_s",
            "total_bytes",
            "packet_count",
        ]
    ]


def main():
    if len(sys.argv) != 3:
        print(
            "Usage: python3 phase1_pcap_to_features.py "
            "<input.pcap> <output.csv>"
        )
        sys.exit(1)

    input_pcap = sys.argv[1]
    output_csv = sys.argv[2]

    print(f"Reading {input_pcap} with TShark...")

    packets = read_packets(input_pcap)

    print(f"Parsed {len(packets)} packets.")

    features = build_features(packets)

    print(f"Built {len(features)} flow-level records:")
    print(features.to_string(index=False))

    features.to_csv(output_csv, index=False)

    print(f"\nSaved to {output_csv}")


if __name__ == "__main__":
    main()
