"""Calls the MCP tools directly, without a model. Needs the rag-assistant index (see README)."""
import json

import server


def test_alert_rule_has_severity_and_runbook():
    r = json.loads(server.get_alert_rule("kubenodenotready"))
    assert r["name"] == "KubeNodeNotReady" and r["severity"] == "warning" and r["runbook"] == "KubeNodeNotReady"


def test_unknown_alert_is_an_error():
    assert "error" in json.loads(server.get_alert_rule("NotAnAlert"))


def test_search_finds_the_runbook_for_a_symptom():
    r = json.loads(server.search_runbooks("pod keeps restarting all the time"))
    assert "KubePodCrashLooping" in [d["runbook"] for d in r["runbooks"]]


def test_search_refuses_off_topic():
    assert json.loads(server.search_runbooks("How do I bake sourdough bread?"))["match"] == "none"


def test_get_runbook_by_name_and_unknown_name():
    assert "KubePodCrashLooping" in server.get_runbook("kubepodcrashlooping")
    assert "error" in json.loads(server.get_runbook("NoSuchRunbook"))


def test_list_alerts_filters():
    r = json.loads(server.list_alerts(severity="critical", component="alertmanager"))
    assert r["count"] >= 2 and all("alertmanager" in n.lower() for n in r["alerts"])
    assert len(r["alerts"]) == len(set(r["alerts"]))
