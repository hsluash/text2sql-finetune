from text2sql.envinfo import collect_environment, format_environment


def test_collect_and_format():
    info = collect_environment(("pydantic", "definitely-not-installed-xyz"))
    assert info["packages"]["pydantic"]
    assert info["packages"]["definitely-not-installed-xyz"] is None
    text = format_environment(info)
    assert "pydantic==" in text
    assert "definitely-not-installed-xyz==NOT INSTALLED" in text
