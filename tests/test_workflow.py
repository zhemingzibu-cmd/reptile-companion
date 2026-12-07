import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent import Agent, make_client
from domain import Store, make_draft, now, save_photo, stamp, statistics
from knowledge import Knowledge

ROOT = Path(__file__).resolve().parents[1]
(ROOT / "logs").mkdir(exist_ok=True)


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / "logs")
        self.folder = Path(self.temp.name)
        self.store = Store(self.folder / "test.sqlite3")
        self.pid = self.store.create_profile("测试守宫", "成体")
        self.kb = Knowledge()

    def tearDown(self):
        self.temp.cleanup()

    def draft(self, **changes):
        return make_draft(self.pid, {"kind": "feed", "occurred_at": stamp(), "food": "蟋蟀", "offered": 3, "observed": None, **changes})

    def test_proposal_does_not_write(self):
        helper = Agent(self.store, self.kb, self.pid)
        result = helper.call("propose_record", {"kind": "feed", "occurred_at": stamp(), "food": "蟋蟀", "offered": 3, "observed": 2, "note": "测试中明确提供的观察"})
        self.assertIn("待主人核对", result["status"])
        self.assertEqual(helper.pending["event"]["offered"], 3)
        self.assertEqual(helper.pending["event"]["observed"], 2)
        self.assertEqual(self.store.events(self.pid), [])

    def test_conversation_requires_model_without_local_fallback(self):
        helper = Agent(self.store, self.kb, self.pid)
        with self.assertRaisesRegex(ValueError, "配置模型服务"):
            helper.respond("准备等会喂三只蟋蟀", [])
        self.assertIsNone(helper.pending)
        self.assertEqual(self.store.events(self.pid), [])

    def test_missing_key_is_not_local_mode(self):
        with self.assertRaisesRegex(ValueError, "API Key"):
            make_client({"base_url": "https://test.invalid/v1", "api_key": "", "model": "test"})

    def test_new_event_does_not_silently_replace_pending(self):
        helper = Agent(self.store, self.kb, self.pid)
        helper.call("propose_record", {"kind": "feed", "occurred_at": stamp(), "food": "蟋蟀", "offered": 3, "observed": 2, "note": "测试观察"})
        token = helper.pending["token"]
        helper.call("propose_record", {"kind": "water", "occurred_at": stamp(), "note": "测试换水"})
        self.assertEqual(helper.pending["token"], token)

    def test_unknown_and_zero_remain_distinct(self):
        unknown = self.draft(observed=None)["event"]
        zero = self.draft(observed=0)["event"]
        self.assertIsNone(unknown["observed"])
        self.assertEqual(zero["observed"], 0)

    def test_confirmation_is_idempotent(self):
        draft = self.draft()
        event_id = self.store.commit(self.pid, draft)
        self.assertEqual(event_id, self.store.commit(self.pid, draft))
        self.assertEqual(len(self.store.events(self.pid)), 1)

    def test_invalid_counts_and_future_rejected(self):
        for offered, observed in [(2, 3), (True, 1), (2.5, 1), (-1, 0)]:
            with self.assertRaises(ValueError):
                self.draft(offered=offered, observed=observed)
        with self.assertRaises(ValueError):
            from datetime import timedelta
            self.draft(occurred_at=stamp(now() + timedelta(days=1)))

    def test_profiles_are_separate(self):
        second = self.store.create_profile("另一只", "暂不确定")
        draft = self.draft()
        with self.assertRaises(ValueError):
            self.store.commit(second, draft)
        event_id = self.store.commit(self.pid, draft)
        with self.assertRaises(ValueError):
            self.store.event(second, event_id)

    def test_revision_conflict_is_not_overwritten(self):
        event_id = self.store.commit(self.pid, self.draft())
        original = self.store.event(self.pid, event_id)
        first = make_draft(self.pid, {**original, "observed": 2}, original)
        stale = make_draft(self.pid, {**original, "observed": 1}, original)
        self.store.commit(self.pid, first)
        with self.assertRaises(ValueError):
            self.store.commit(self.pid, stale)
        self.assertEqual(self.store.event(self.pid, event_id)["observed"], 2)

    def test_demo_cleanup_keeps_real_history_and_is_repeatable(self):
        real_event_id = self.store.commit(self.pid, self.draft(observed=2))
        real_followup = self.store.add_followup(self.pid, "保留真实话题")
        demo_id = self.store.create_profile("遗留演示", "成体", is_demo=True, profile_id="demo")
        event_id = self.store.commit(demo_id, make_draft(demo_id, {"kind": "water", "occurred_at": stamp(), "note": "测试演示数据"}))
        old = self.store.event(demo_id, event_id)
        self.store.commit(demo_id, make_draft(demo_id, {**old, "note": "测试演示修改"}, old))
        self.store.add_followup(demo_id, "测试演示话题")
        self.assertEqual(self.store.remove_demo_profiles(), 1)
        self.assertEqual(self.store.remove_demo_profiles(), 0)
        self.assertEqual([p["id"] for p in self.store.profiles()], [self.pid])
        self.assertEqual(self.store.event(self.pid, real_event_id)["observed"], 2)
        self.assertEqual(self.store.followups(self.pid)[0]["id"], real_followup)
        with self.store.connect() as db:
            self.assertFalse(db.execute("PRAGMA foreign_key_check").fetchall())
            self.assertEqual(db.execute("SELECT COUNT(*) FROM revisions").fetchone()[0], 0)

    def test_profile_and_followup_persist(self):
        item_id = self.store.add_followup(self.pid, "下次聊新躲避屋")
        other_store = Store(self.store.path)
        self.assertEqual(other_store.profile(self.pid)["name"], "测试守宫")
        self.assertEqual(other_store.followups(self.pid)[0]["id"], item_id)
        other_store.close_followup(self.pid, item_id)
        self.assertEqual(self.store.followups(self.pid), [])

    def test_empty_statistics_do_not_claim_missing_care(self):
        result = statistics([])
        self.assertEqual(result["recorded_days"], 0)
        self.assertIsNone(result["weight_change_g"])
        self.assertIn("不代表未照护", result["interpretation"])

    def test_retrieval_returns_source_and_abstains(self):
        result = self.kb.search("蜕皮后脚趾残皮")
        self.assertTrue(result["matches"])
        self.assertIn("source", result["matches"][0])
        self.assertEqual(self.kb.search("火星飞船的发动机推力是多少")["matches"], [])

    def test_import_and_embedding_index_use_same_model(self):
        (self.folder / "knowledge").mkdir()
        (self.folder / "knowledge" / "cards.json").write_text("[]", encoding="utf-8")
        kb = Knowledge(self.folder)
        self.assertEqual(kb.add_document("观察.md", "年糕昨晚在新躲避屋探头。".encode()), 1)
        calls = []

        def embedding(**kwargs):
            calls.append(kwargs["model"])
            count = len(kwargs["input"]) if isinstance(kwargs["input"], list) else 1
            return SimpleNamespace(data=[SimpleNamespace(index=i, embedding=[1., 0.]) for i in range(count)])

        client = SimpleNamespace(base_url="https://test.invalid/v1/", embeddings=SimpleNamespace(create=embedding))
        kb.build_index(client, "test-embedding")
        self.assertEqual(kb.search("躲避屋", client)["method"], "向量检索")
        self.assertEqual(calls, ["test-embedding", "test-embedding"])
        kb.add_document("新增.txt", "新增的称重观察。".encode())
        self.assertEqual(kb.search("称重", client)["method"], "本地关键词")

    def test_photo_reencoded(self):
        from PIL import Image
        buffer = io.BytesIO()
        Image.new("RGB", (20, 20), "green").save(buffer, format="PNG")
        relative = save_photo(buffer.getvalue(), self.pid, self.folder)
        self.assertTrue((self.folder / relative).is_file())
        self.assertEqual(Path(relative).suffix, ".jpg")

    def test_model_tool_roundtrip_with_mock_api(self):
        class Message:
            def __init__(self, calls=None, content=None):
                self.tool_calls, self.content = calls, content

            def model_dump(self, **kwargs):
                return {"role": "assistant", "tool_calls": [{"id": "call1", "type": "function", "function": {"name": "get_pet_profile", "arguments": "{}"}}]}

        calls = [SimpleNamespace(id="call1", function=SimpleNamespace(name="get_pet_profile", arguments="{}"))]
        responses = iter([SimpleNamespace(choices=[SimpleNamespace(message=Message(calls))]),
                          SimpleNamespace(choices=[SimpleNamespace(message=Message(content="它叫测试守宫。"))])])
        received = []

        def complete(**kwargs):
            received.append(json.loads(json.dumps(kwargs["messages"])))
            return next(responses)

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=complete)))
        with patch("agent.make_client", return_value=client):
            helper = Agent(self.store, self.kb, self.pid)
            answer = helper.respond("它叫什么名字", [], {"model": "test", "api_key": "not-a-real-key", "base_url": "https://test.invalid/v1"})
        self.assertIn("测试守宫", answer)
        self.assertEqual(received[1][-1]["role"], "tool")
        self.assertEqual(helper.traces[0]["tool"], "get_pet_profile")
        self.assertEqual(self.store.events(self.pid), [])


if __name__ == "__main__":
    unittest.main()
