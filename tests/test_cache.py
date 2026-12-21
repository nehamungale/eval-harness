from eval_lab.cache import ResultCache, cache_key


def test_cache_key_changes_with_plan(tmp_path):
    a = cache_key("m", "prompt", {"temperature": 0}, "plan-a")
    b = cache_key("m", "prompt", {"temperature": 0}, "plan-b")
    assert a != b
    cache = ResultCache(tmp_path)
    cache.set(a, {"ok": True})
    assert cache.get(a)["ok"] is True
    assert cache.get(b) is None


def test_cache_key_changes_with_case_fingerprint():
    a = cache_key("m", "prompt", {"temperature": 0}, "plan", extra={"item": "1", "case": "aaa"})
    b = cache_key("m", "prompt", {"temperature": 0}, "plan", extra={"item": "1", "case": "bbb"})
    assert a != b
