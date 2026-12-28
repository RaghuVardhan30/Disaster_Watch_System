import chat

def test_intents():
    assert chat.intent("will it flood") == "flood"
    assert chat.intent("forest fire chance") == "fire"
    assert chat.intent("rainfall forecast") == "rain"
    assert chat.intent("zzz qqq") == "unknown"
