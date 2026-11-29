import json

import llm


def test_parse_label_accepts_valid_json():
    assert llm.parse_label('{"label": "flag", "confidence": 0.9, "reason": "insult"}') == ('flag', 0.9, 'insult')


def test_parse_label_rejects_broken_output():
    assert llm.parse_label('not json') is None
    assert llm.parse_label('{"label": "maybe", "confidence": 0.9}') is None
    assert llm.parse_label('{"label": "flag", "confidence": 7}') is None


def test_cache_calls_the_model_once(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    calls = []

    def fake_call():
        calls.append(1)
        return {'label': 'allow'}

    first = llm.cached('no_tools_v1', 'q1', fake_call)
    second = llm.cached('no_tools_v1', 'q1', fake_call)
    assert first == second == {'label': 'allow'}
    assert len(calls) == 1
    assert json.load(open(tmp_path / f'cache/{llm.MODEL}/no_tools_v1/q1.json')) == {'label': 'allow'}


def test_cost_per_1000():
    # 1M input and 1M output tokens over 1,000 questions at list price.
    assert abs(llm.cost_per_1000(1_000_000, 1_000_000, 1000) - (llm.PRICE_INPUT + llm.PRICE_OUTPUT)) < 1e-9


def test_quota_ids_are_read_from_the_error_text():
    body = ("{'details': [{'violations': [{'quotaId': 'GenerateRequestsPerMinutePerProjectPerModel-FreeTier'}, "
            "{'quotaId': 'GenerateRequestsPerDayPerProjectPerModel-FreeTier'}]}]}")
    assert llm.violated_quotas(body) == ['GenerateRequestsPerMinutePerProjectPerModel-FreeTier',
                                         'GenerateRequestsPerDayPerProjectPerModel-FreeTier']
