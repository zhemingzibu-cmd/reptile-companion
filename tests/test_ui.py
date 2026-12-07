import os
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from openai.types.chat import ChatCompletionMessage
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from domain import Store, make_draft, stamp


class InterfaceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / "logs")
        self.db = Path(self.temp.name) / "ui.sqlite3"
        self.env = patch.dict(os.environ, {"XIYOUJI_DB_PATH": str(self.db)})
        self.env.start()
        self.app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15).run()
        self.assertFalse(self.app.exception)

    def tearDown(self):
        self.env.stop()
        self.temp.cleanup()

    def create_profile(self):
        self.app.text_input(key="new_name").set_value("我的测试守宫")
        self.app.button(key="create_profile").click().run()
        self.assertFalse(self.app.exception)
        return self.app.session_state.active_profile

    def configure_model(self):
        self.app.text_input(key="api_url").set_value("https://test.invalid/v1")
        self.app.text_input(key="api_model").set_value("test-model")
        self.app.text_input(key="api_key").set_value("ui-test-key").run()

    def test_first_visit_has_no_demo_or_local_mode(self):
        self.assertEqual(Store(self.db).profiles(), [])
        self.assertEqual(len(self.app.chat_input), 0)
        rendered = " ".join(str(element.value) for element in [*self.app.markdown, *self.app.caption, *self.app.info])
        self.assertNotIn("年糕", rendered)
        self.assertNotIn("本地体验", rendered)
        self.assertNotIn("虚构示例", rendered)
        self.create_profile()
        self.assertTrue(self.app.chat_input(key="chat").disabled)
        self.assertEqual(len(Store(self.db).profiles()), 1)
        self.assertEqual(Store(self.db).events(self.app.session_state.active_profile), [])

    def test_chat_draft_edit_confirm_and_persistence(self):
        pid = self.create_profile()
        self.configure_model()
        tool_message = ChatCompletionMessage(role="assistant", content=None, tool_calls=[{
            "id": "record-call", "type": "function", "function": {"name": "propose_record", "arguments":
            json.dumps({"kind": "feed", "occurred_at": stamp(), "food": "蟋蟀", "offered": 3, "observed": 2, "note": "测试中提供的观察"}, ensure_ascii=False)}}])
        answer = ChatCompletionMessage(role="assistant", content="请核对待确认的记录卡。")
        responses = iter([tool_message, answer])
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs:
            SimpleNamespace(choices=[SimpleNamespace(message=next(responses))]))))
        with patch("agent.make_client", return_value=client):
            self.app.chat_input(key="chat").set_value("刚喂了三只蟋蟀，只看到吃了两只。").run()
        self.assertFalse(self.app.exception)
        pending = self.app.session_state.pending
        self.assertEqual(Store(self.db).events(pid), [])
        self.app.number_input(key=f'observed_{pending["token"]}').set_value(1)
        self.app.button(key=f'confirm_{pending["token"]}').click().run()
        self.assertFalse(self.app.exception)
        records = Store(self.db).events(pid)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["observed"], 1)
        restarted = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15).run()
        self.assertFalse(restarted.exception)
        self.assertEqual(Store(self.db).events(pid)[0]["observed"], 1)

    def test_timeline_journal_and_correction(self):
        pid = self.create_profile()
        record_id = Store(self.db).commit(pid, make_draft(pid, {"kind": "water", "occurred_at": stamp(), "note": "测试实际换水"}))
        self.app.segmented_control(key="view").set_value("成长时间线").run()
        self.assertFalse(self.app.exception)
        self.assertTrue(self.app.button(key="generate_journal").disabled)
        self.configure_model()
        with patch("agent.Agent.respond", return_value="我的测试守宫的换水手账"):
            self.app.button(key="generate_journal").click().run()
        self.assertIn("我的测试守宫", self.app.session_state.journal["text"])
        self.app.button(key=f'edit_{record_id}').click().run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.app.session_state.pending["target_id"], record_id)

    def test_bookshelf_and_profile_switch_clear_draft(self):
        self.create_profile()
        self.app.segmented_control(key="view").set_value("资料小书架").run()
        self.app.text_input(key="knowledge_query").set_value("蜕皮残皮")
        self.app.button(key="search_knowledge").click().run()
        self.assertFalse(self.app.exception)
        self.assertTrue(self.app.session_state.book_results["matches"])
        self.app.segmented_control(key="view").set_value("一起照顾").run()
        self.app.button(key="manual_record").click().run()
        self.assertIsNotNone(self.app.session_state.pending)
        self.create_profile()
        self.assertIsNone(self.app.session_state.pending)

    def test_voice_returns_simplified_and_new_recording_clears_old_text(self):
        from test_speech import sample_recording
        pid = self.create_profile()
        self.configure_model()
        self.app.audio_input[0].upload("quiet.wav", sample_recording()).run()
        self.assertFalse(self.app.exception)
        calls = []
        def create(**kwargs):
            calls.append(kwargs)
            return SimpleNamespace(text="剛餵了三隻蟋蟀，還沒看到它吃。")
        client = SimpleNamespace(audio=SimpleNamespace(transcriptions=SimpleNamespace(create=create)))
        with patch("agent.make_client", return_value=client):
            self.app.button(key="transcribe").click().run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.app.session_state.transcript, "刚喂了三只蟋蟀，还没看到它吃。")
        self.assertEqual(len(calls), 1)
        self.assertFalse(Store(self.db).events(pid))
        self.app.audio_input[0].upload("new.wav", sample_recording(amplitude=150)).run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.app.session_state.transcript, "")
        self.assertTrue(self.app.button(key="send_transcript").disabled)


if __name__ == "__main__":
    unittest.main()
