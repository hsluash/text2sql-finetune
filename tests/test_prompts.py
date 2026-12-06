from text2sql.prompts import build_messages, build_user_prompt

CTX = "CREATE TABLE t (a INT)"


def test_zero_shot_messages_are_system_plus_user():
    messages = build_messages(CTX, "how many?")
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[1]["content"] == build_user_prompt(CTX, "how many?")


def test_few_shot_examples_come_before_the_real_question():
    examples = [
        {"context": "CREATE TABLE x (b INT)", "question": "q1", "answer": "SELECT b FROM x"}
    ]
    messages = build_messages(CTX, "how many?", examples)
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert messages[2]["content"] == "SELECT b FROM x"
    assert messages[-1]["content"] == build_user_prompt(CTX, "how many?")
