from agent import TOOLS, run_tool


def test_tools_declared():
    assert {f.name for f in TOOLS.function_declarations} == {'get_policy', 'find_similar'}


def test_get_policy_returns_the_policy_file():
    assert 'insincere' in run_tool('get_policy', {})['policy']


def test_unknown_tool_returns_an_error_instead_of_crashing():
    assert 'error' in run_tool('delete_everything', {})
