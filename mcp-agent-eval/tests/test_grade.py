from evaluate import grade

TASK = {"expected_calls": [{"tool": "get_alert_rule", "args": {"alert_name": "KubeNodeNotReady"}},
                           {"tool": "get_runbook", "args": {"name": "KubeNodeNotReady"}}],
        "grade": {"must_mention": ["warning"]}}


def trace(calls, answer="It is a warning."):
    steps = [{"type": "tool", "name": n, "arguments": a, "error": e} for n, a, e in calls]
    steps.append({"type": "llm", "content": answer, "prompt_tokens": 10, "completion_tokens": 5})
    return {"steps": steps, "answer": answer, "seconds": 1.0}


def test_correct_sequence_passes():
    g = grade(TASK, trace([("get_alert_rule", {"alert_name": "kubenodenotready"}, None),
                           ("get_runbook", {"name": "KubeNodeNotReady"}, None)]))
    assert g["tool_choice"] and g["arguments"] and g["sequence"] and g["answer"] and g["success"]


def test_wrong_order_fails_sequence_but_not_arguments():
    g = grade(TASK, trace([("get_runbook", {"name": "KubeNodeNotReady"}, None),
                           ("get_alert_rule", {"alert_name": "KubeNodeNotReady"}, None)]))
    assert not g["tool_choice"] and g["arguments"] and not g["sequence"] and not g["success"]


def test_extra_calls_in_between_are_allowed():
    g = grade(TASK, trace([("get_alert_rule", {"alert_name": "KubeNodeNotReady"}, None),
                           ("search_runbooks", {"query": "node"}, None),
                           ("get_runbook", {"name": "KubeNodeNotReady"}, None)]))
    assert g["sequence"] and g["success"]


def test_missing_mention_fails_answer():
    g = grade(TASK, trace([("get_alert_rule", {"alert_name": "KubeNodeNotReady"}, None),
                           ("get_runbook", {"name": "KubeNodeNotReady"}, None)], answer="Restart the node."))
    assert g["sequence"] and not g["answer"] and not g["success"]


def test_off_topic_needs_no_tool_call():
    task = {"expected_calls": [], "grade": {"no_tools": True}}
    assert grade(task, trace([], answer="Canberra."))["success"]
    assert not grade(task, trace([("search_runbooks", {"query": "capital"}, None)], answer="Canberra."))["success"]


def test_list_needs_half_of_the_names():
    task = {"expected_calls": [{"tool": "list_alerts", "args": {"severity": "critical", "component": "etcd"}}],
            "grade": {"must_mention_fraction": 0.5, "names": ["etcdNoLeader", "etcdInsufficientMembers", "etcdA", "etcdB"]}}
    call = [("list_alerts", {"severity": "Critical", "component": "etcd"}, None)]
    assert grade(task, trace(call, answer="etcdNoLeader and etcdInsufficientMembers"))["success"]
    assert not grade(task, trace(call, answer="etcdNoLeader"))["success"]


def test_failed_calls_are_counted():
    g = grade(TASK, trace([("get_alert_rule", {"alert_name": "Nope"}, "not_found")]))
    assert g["failed_calls"] == 1 and not g["arguments"]


def test_parse_call_repairs_doubled_braces_and_marks_them():
    from agent import parse_call
    assert parse_call('{"name": "a", "arguments": {"x": 1}}') == ({"name": "a", "arguments": {"x": 1}}, False)
    for raw in ['{{"name": "a", "arguments": {"x": 1}}}}', '{{"name": "a", "arguments": {"x": 1}}']:
        assert parse_call(raw) == ({"name": "a", "arguments": {"x": 1}}, True)
    assert parse_call("not json") == (None, False)
