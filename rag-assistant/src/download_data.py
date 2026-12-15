"""Download the open-source data: python -m src.download_data

  * 108 Kubernetes runbooks (prometheus-operator/runbooks, Apache 2.0)
  * the alert rules that point to them (prometheus-operator/kube-prometheus, Apache 2.0),
    which are only needed for the examples and the benchmark
"""
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import yaml

from . import config

SOURCES = {  # fixed versions, so that results can be repeated
    "runbooks": ("https://github.com/prometheus-operator/runbooks.git", "a685d14cf5128bb30e2bf935c3983decd772d885"),
    "rules": ("https://github.com/prometheus-operator/kube-prometheus.git", "49821cc5940e6677f0fb6c02ab0e950e5c67bd6f"),
}


def fetch(name: str, dest: Path) -> Path:
    url, commit = SOURCES[name]
    for cmd in (["init", "-q", str(dest)], ["-C", str(dest), "fetch", "-q", "--depth", "1", url, commit],
                ["-C", str(dest), "checkout", "-q", "FETCH_HEAD"]):
        subprocess.run(["git", *cmd], check=True)
    return dest


def fill_in(template: str | None) -> str:
    """Alert texts contain placeholders such as {{ $labels.pod }}. Drop them."""
    return re.sub(r"\s+", " ", re.sub(r"\{\{.*?\}\}", "", template or "", flags=re.S)).strip()


def read_alerts(folder: Path) -> list[dict]:
    alerts = []
    for path in sorted(folder.glob("*ule.yaml")):
        for group in yaml.safe_load(path.read_text())["spec"]["groups"]:
            for rule in group["rules"]:
                if "alert" not in rule:
                    continue
                notes = rule["annotations"]
                alerts.append({
                    "name": rule["alert"],
                    "severity": rule["labels"].get("severity", ""),
                    "text": f"{fill_in(notes.get('summary'))} {fill_in(notes.get('description') or notes.get('message'))}".strip(),
                    "runbook_url": notes.get("runbook_url", ""),
                })
    return alerts


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        books = fetch("runbooks", Path(tmp) / "runbooks") / "content" / "runbooks"
        pages = [p for p in sorted(books.glob("**/*.md")) if p.name != "_index.md"]
        for page in pages:
            target = config.RUNBOOKS / page.relative_to(books)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(page, target)
        alerts = read_alerts(fetch("rules", Path(tmp) / "rules") / "manifests")
    config.ALERTS.write_text(json.dumps(alerts, indent=1))
    print(f"{len(pages)} runbooks and {len(alerts)} alert rules downloaded")


if __name__ == "__main__":
    main()
