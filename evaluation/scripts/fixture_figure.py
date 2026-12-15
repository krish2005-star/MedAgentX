"""Export the measured fixture runs to a CSV and an SVG latency figure."""

import argparse
import csv
from html import escape
import json
from pathlib import Path


def render(payload, destination):
    if payload["manifest"]["kind"] != "software_fixture":
        raise ValueError("Expected an offline fixture manifest.")
    destination.mkdir(parents=True, exist_ok=True)
    rows = payload["observations"]
    with (destination/"fixture-observations.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=("arm", "case_id", "latency_seconds", "report_status", "attempts"))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in writer.fieldnames})
    points = [(arm, result["latency_seconds"]["median"] * 1000) for arm, result in payload["summary"].items()]
    scale = max((value for _, value in points), default=1) or 1
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 700 {85+44*len(points)}">',
             '<title>Mock software fixture latency, three bundled cases per arm</title>',
             '<rect width="100%" height="100%" fill="white"/>',
             '<text x="20" y="32" font-size="19">Mock workflow median latency (ms)</text>']
    for index, (arm, value) in enumerate(points):
        y = 65 + index*44
        width = value*490/scale
        lines.extend((f'<text x="20" y="{y+17}">{escape(arm)}</text>',
                      f'<rect x="77" y="{y}" height="24" width="{width:.2f}" fill="#0f766e"/>',
                      f'<text x="{87+width:.2f}" y="{y+17}">{value:.2f}</text>'))
    (destination/"mock-latency.svg").write_text("\n".join(lines+["</svg>"])+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    render(json.loads(args.results.read_text()), args.destination)


if __name__ == "__main__":
    main()
