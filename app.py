from __future__ import annotations

import hashlib
import json
import os
import uuid
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from agent import Agent, make_client, safe_error
from domain import KINDS, LOCAL_TZ, STAGES, Store, brief, make_draft, now, parse_time, save_photo, stamp, statistics, validate_event
from knowledge import Knowledge
from photo_analysis import analyze_photo, observation_event, prepare_image, save_report
from speech import transcribe_audio
from text_utils import simplified

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="养爬搭子", page_icon="🦎", layout="wide")
store = Store(os.environ.get("XIYOUJI_DB_PATH") or None)
library = Knowledge()
store.remove_demo_profiles()

for key, value in {"messages": [], "pending": None, "journal": None, "view": "一起照顾", "flash": "", "photo_result": None, "draft_attachments": {}, "transcript": "", "voice_audio_digest": None}.items():
    st.session_state.setdefault(key, value)
if st.session_state.get("next_profile"):
    st.session_state.active_profile = st.session_state.pop("next_profile")


def begin_edit(profile_id: str, event_id: str) -> None:
    if st.session_state.pending is not None:
        st.session_state.flash = "还有一张待确认卡，先保存或放下它，再更正另一条记录。"
        return
    original = store.event(profile_id, event_id)
    st.session_state.pending = make_draft(profile_id, original, original)
    st.session_state.view = "一起照顾"


def blank_card(profile_id: str) -> None:
    if st.session_state.pending is not None:
        st.session_state.flash = "还有一张待确认卡，先处理它，再记录另一件小事。"
        return
    st.session_state.pending = {"token": uuid.uuid4().hex, "profile_id": profile_id,
                                "event": {"kind": "observe", "occurred_at": stamp(), "note": ""}}
    st.session_state.view = "一起照顾"


with st.sidebar:
    st.markdown("### 🦎 养爬搭子")
    st.caption("一个记得我们共同经历的爬宠搭子")
    profiles = store.profiles()
    profile_by_id = {p["id"]: p for p in profiles}
    if st.session_state.get("active_profile") not in profile_by_id:
        st.session_state.pop("active_profile", None)
    selected_profile_id = st.selectbox("今天和谁一起", list(profile_by_id), key="active_profile",
                              format_func=lambda pid: profile_by_id[pid]["name"]) if profiles else None
    if st.session_state.get("previous_profile") != selected_profile_id:
        st.session_state.update(messages=[], pending=None, journal=None, book_results=None, photo_result=None, draft_attachments={}, transcript="", voice_audio_digest=None, previous_profile=selected_profile_id)
    sidebar_profile = store.profile(selected_profile_id) if selected_profile_id else None
    if sidebar_profile:
        st.caption("豹纹守宫 · " + sidebar_profile["stage"])
    with st.expander("档案与交流偏好") if sidebar_profile else st.container():
        if sidebar_profile:
            with st.form(f"profile_{selected_profile_id}"):
                pname = st.text_input("它的名字", value=sidebar_profile["name"], max_chars=30, key=f"pname_{selected_profile_id}")
                pstage = st.selectbox("生长阶段", STAGES, index=STAGES.index(sidebar_profile["stage"]), key=f"pstage_{selected_profile_id}")
                pnotes = st.text_area("希望搭子记住的事", value=sidebar_profile["notes"], max_chars=800, key=f"pnotes_{selected_profile_id}", placeholder="例如：喜欢简短交流；最近换过躲避屋。")
                if st.form_submit_button("保存档案", key="save_profile", width="stretch"):
                    try:
                        store.update_profile(str(selected_profile_id), pname, pstage, pnotes)
                        st.session_state.flash = "档案更新好了。"
                        st.rerun()
                    except ValueError as error:
                        st.error(str(error))
    with st.expander("建立自己的档案", expanded=not profiles):
        st.caption("这一版聚焦豹纹守宫。每份档案的记录彼此独立。")
        with st.form("new_profile"):
            new_name = st.text_input("给它起个名字", max_chars=30, key="new_name")
            new_stage = st.selectbox("目前的生长阶段", STAGES, key="new_stage")
            if st.form_submit_button("开始我们的记录", key="create_profile", width="stretch"):
                try:
                    st.session_state.next_profile = store.create_profile(new_name, new_stage)
                    st.rerun()
                except ValueError as error:
                    st.error(str(error))
    st.divider()
    st.markdown("#### 连接模型")
    st.text_input("API 地址", value="https://api.openai.com/v1", key="api_url", persist_state="session")
    st.caption("一般以 /v1 结尾，例如 https://api.openai-proxy.org/v1；忘了写会自动补。")
    st.text_input("对话模型", value="gpt-4o-mini", key="api_model", persist_state="session")
    st.text_input("API Key", type="password", key="api_key", persist_state="session")
    config = {"base_url": st.session_state.api_url, "model": st.session_state.api_model, "api_key": st.session_state.api_key}
    model_ready = all(value.strip() for value in config.values())
    st.caption("发送消息时，会将对话、必要的档案和工具结果发送到你填写的平台。密钥仅保存在当前会话。")
    st.divider()
    st.caption("下次还想聊")
    followups = store.followups(selected_profile_id) if selected_profile_id else []
    for followup in followups[:3]:
        with st.container(border=True):
            st.write(followup["question"])
            if st.button("这件事聊过啦", key=f'close_{followup["id"]}', icon=":material/check:"):
                store.close_followup(str(selected_profile_id), followup["id"])
                st.rerun()
    with st.popover("留一个下次的话题", icon=":material/bookmark:", disabled=selected_profile_id is None):
        with st.form("followup_form"):
            question = st.text_input("下次想聊什么", max_chars=200, key="followup_question")
            if st.form_submit_button("记住这个话题", key="save_followup"):
                try:
                    store.add_followup(str(selected_profile_id), question)
                    st.rerun()
                except ValueError as error:
                    st.error(str(error))

if selected_profile_id is None or sidebar_profile is None:
    st.title("从你的第一份档案开始。")
    st.write("在左侧填写爬宠的名字和生长阶段，建立只属于你的真实档案。")
    st.caption("档案不会预填经历。建立后，每条照护记录都由你核对确认。")
    st.stop()

profile_id = str(selected_profile_id)
profile = store.profile(profile_id)

events = store.events(profile_id)
stats = statistics(events)
st.caption("XI YOU JI  /  共同照护 · 共同记忆")
st.title(f'今天，也和{profile["name"]}一起。')
st.write("把刚刚发生的小事告诉我，我们一起记住它。")
if st.session_state.flash:
    st.success(st.session_state.flash, icon=":material/check_circle:")
    st.session_state.flash = ""
st.segmented_control("我们一起", ["一起照顾", "成长时间线", "资料小书架"], key="view", required=True, label_visibility="collapsed")


def source_cards(sources: list[dict]) -> None:
    seen = set()
    for source in sources:
        if source["id"] in seen:
            continue
        seen.add(source["id"])
        with st.container(border=True):
            st.markdown(f'**{source["title"]}**')
            st.write(source["text"])
            st.caption(f'{source["source"]} · {source["location"]} · 核对：{source["checked"]}')
            if source.get("url", "").startswith("https://"):
                st.link_button("查看原始来源", source["url"], icon=":material/open_in_new:")


def record_editor() -> None:
    pending = st.session_state.pending
    if not pending or pending["profile_id"] != profile_id:
        return
    event = pending["event"]
    token = pending["token"]
    attachment = st.session_state.draft_attachments.get(token)
    with st.container(border=True):
        st.subheader("一起核对这张记录卡", anchor=False)
        st.caption("修改原记录" if pending.get("target_id") else "尚未保存 · 确认后才加入成长时间线")
        kind = st.selectbox("这是什么小事", list(KINDS), index=list(KINDS).index(event["kind"]), format_func=lambda k: KINDS[k], key=f"kind_{token}")
        use_attached = False
        if attachment:
            st.image(attachment["image"], width=280, alt="本次图片分析对应的照片")
            use_attached = st.checkbox("沿用这张识别照片", value=True, key=f"use_analysis_photo_{token}")
            st.caption("下方拍摄或上传新照片，会替换这一张。确认保存时，图片分析报告也会归档。")
        photo_source = st.segmented_control("配图方式", ["上传照片", "摄像头拍照"], default="上传照片", required=True, key=f"photo_source_{token}")
        with st.form(f"draft_{token}"):
            occurred = parse_time(event["occurred_at"])
            columns = st.columns(2)
            with columns[0]:
                occurred_date = st.date_input("发生日期", value=occurred.date(), max_value=now().date(), key=f"date_{token}")
            with columns[1]:
                occurred_time = st.time_input("发生时间", value=occurred.time().replace(tzinfo=None), key=f"time_{token}")
            offered, observed, weight, food = None, None, None, ""
            if kind == "feed":
                food = st.text_input("食物", value=event.get("food", ""), max_chars=60, key=f"food_{token}", placeholder="例如：蟋蟀；不知道时可留空")
                counts = st.columns(2)
                with counts[0]:
                    offered = st.number_input("投喂数量（只）", min_value=0, max_value=1000, value=event.get("offered"), step=1, key=f"offered_{token}", placeholder="未知时留空")
                with counts[1]:
                    observed = st.number_input("观察吃下（只）", min_value=0, max_value=1000, value=event.get("observed"), step=1, key=f"observed_{token}", placeholder="未确认时留空")
                st.caption("观察到吃下两只，不代表整餐最终只吃了两只。未知留空，明确观察到未进食才记 0。")
            if kind == "weight":
                weight = st.number_input("实测体重（g）", min_value=0.01, max_value=2000.0, value=float(event["weight_g"]) if event.get("weight_g") else None, step=0.1, key=f"weight_{token}", placeholder="填写秤的实测读数")
            note = st.text_area("现场描述 / 想留下的小事", value=event.get("note", ""), max_chars=1200, key=f"note_{token}", placeholder="只写你实际观察到或完成的事。")
            if photo_source == "摄像头拍照":
                st.caption("允许浏览器使用摄像头后，拍一张并预览。可以重拍，确认保存时才归档。")
                photo = st.camera_input("拍下这次小发现", key=f"camera_{token}", resolution="720p", help="若无法开启，请检查浏览器和 Windows 的摄像头权限，也可以切换到上传照片。")
            else:
                photo = st.file_uploader("配一张照片（可选）", type=["jpg", "jpeg", "png", "webp"], key=f"photo_{token}")
            st.caption("照片配合你的描述保存；这一版不会根据照片诊断或推测动物心理。")
            buttons = st.columns(2)
            with buttons[0]:
                save = st.form_submit_button("确认保存", key=f"confirm_{token}", type="primary", width="stretch", icon=":material/check:")
            with buttons[1]:
                cancel = st.form_submit_button("暂不保存", key=f"cancel_{token}", width="stretch")
            if save:
                try:
                    clean = validate_event({"kind": kind, "occurred_at": stamp(datetime.combine(occurred_date, occurred_time, LOCAL_TZ)), "food": food,
                                            "offered": offered, "observed": observed, "weight_g": weight, "note": note})
                    confirmed = {**pending, "event": clean}
                    image_data = photo.getvalue() if photo else (attachment["image"] if attachment and use_attached else None)
                    photo_path = save_photo(image_data, profile_id) if image_data else None
                    event_id = store.commit(profile_id, confirmed, photo_path)
                    report_warning = ""
                    if attachment:
                        try:
                            save_report(attachment["report"], attachment["image"], ROOT / "data" / "analyses", event_id)
                        except OSError:
                            report_warning = " 记录已保存；分析报告归档失败，可在分析面板重新导出。"
                    st.session_state.messages.append({"role": "assistant", "content": f'已经按你确认的内容保存：{brief(clean)}。以后我们可以在时间线找到它。',
                                                       "traces": [{"tool": "主人确认 → 保存记录", "arguments": {"event_id": event_id}, "result": clean}], "sources": []})
                    st.session_state.pending = None
                    st.session_state.draft_attachments.pop(token, None)
                    st.session_state.flash = "这一刻，已经留下来了。" + report_warning
                    st.rerun()
                except (ValueError, OSError) as error:
                    st.error(str(error))
            if cancel:
                st.session_state.pending = None
                st.session_state.draft_attachments.pop(token, None)
                st.rerun()


def handle_message(text: str) -> None:
    if not model_ready:
        st.info("请先在左侧填写 API 地址、对话模型和 API Key。")
        return
    if not text.strip():
        return
    if len(text) > 4000:
        st.error("这段话有点长，请控制在 4000 字内。")
        return
    history = st.session_state.messages.copy()
    st.session_state.messages.append({"role": "user", "content": text})
    previous_pending = st.session_state.pending
    helper = Agent(store, library, profile_id, previous_pending)
    with st.status("正在整理这次小事…", expanded=False) as status:
        try:
            answer = helper.respond(text, history, config)
            status.update(label="整理好了", state="complete")
        except Exception as error:
            answer = "这次模型请求未完成：" + safe_error(error, config["api_key"] if config else "") + "\n\n可以核对 API 地址、模型和平台额度后重试。"
            status.update(label="这次请求没有完成", state="error")
    st.session_state.pending = helper.pending
    if previous_pending and helper.pending and helper.allow_replace and previous_pending["token"] != helper.pending["token"]:
        previous_attachment = st.session_state.draft_attachments.pop(previous_pending["token"], None)
        if previous_attachment:
            st.session_state.draft_attachments[helper.pending["token"]] = previous_attachment
    st.session_state.messages.append({"role": "assistant", "content": answer, "traces": helper.traces, "sources": helper.sources})
    st.session_state.messages = st.session_state.messages[-30:]
    st.rerun()


def photo_analysis_panel() -> None:
    with st.expander("拍照识别与联网分析", icon=":material/photo_camera:"):
        st.caption("观察照片，结合这只蜥蜴的已确认记录，再查询 RSPCA、VCA 的公开饲养资料。")
        capture_mode = st.segmented_control("提供图片", ["上传图片", "现在拍照"], default="上传图片", required=True, key=f"analysis_capture_{profile_id}")
        if capture_mode == "现在拍照":
            image_file = st.camera_input("拍下想一起分析的画面", key=f"analysis_camera_{profile_id}", resolution="720p")
        else:
            image_file = st.file_uploader("选择一张蜥蜴或饲养环境照片", type=["jpg", "jpeg", "png", "webp"], key=f"analysis_upload_{profile_id}")
        image_bytes = None
        raw_bytes = None
        if image_file:
            try:
                raw_bytes = image_file.getvalue()
                image_bytes = prepare_image(raw_bytes)
                st.image(image_bytes, width=360, alt="待识别和核对的照片")
            except (ValueError, OSError) as error:
                st.error(str(error))
        question = st.text_area("这张照片里，你想了解什么", key=f"analysis_question_{profile_id}", max_chars=1000,
                                placeholder="例如：请看看脚趾附近的可见细节，查一下相关资料；或观察饲养箱布置。")
        vision_model = st.text_input("图片识别模型", value=config["model"] if config else "gpt-4o-mini", key="vision_model", persist_state="session",
                                     help="需要所填平台支持图片输入的模型。API 地址和密钥沿用左侧配置。")
        online = st.checkbox("同时查询联网饲养资料", value=True, key="analysis_online")
        if not model_ready:
            st.info("先在左侧填写支持图片输入的模型服务。")
        st.caption("开始后会把照片与必要的个体记录发送到你填写的平台，并产生模型调用费用。图像判断和资料解释都需要你结合现场核对。")
        has_pending_analysis = bool(st.session_state.pending and st.session_state.draft_attachments.get(st.session_state.pending["token"]))
        disabled = image_bytes is None or not model_ready or has_pending_analysis
        if st.button("识别图片并分析资料", key="analyze_photo", type="primary", icon=":material/image_search:", disabled=disabled) and config and raw_bytes is not None and image_bytes is not None:
            try:
                with st.status("正在分析这张照片…", expanded=True) as status:
                    result = analyze_photo(raw_bytes, question, config, vision_model, store, library, profile_id, online, progress=lambda label: st.write(label))
                    status.update(label="图像与资料分析已完成" if not result["assessment_error"] else "已识别图像，综合分析尚未完成", state="complete" if not result["assessment_error"] else "error")
                st.session_state.photo_result = {"report": result, "image": image_bytes}
            except Exception as error:
                st.error("图片分析未完成：" + safe_error(error, config["api_key"]))
                st.caption("请检查模型是否支持图片输入，以及所填平台的 API 地址和可用额度。")
        if has_pending_analysis:
            st.caption("先处理当前图片观察的待确认卡，再分析另一张照片。")
        bundle = st.session_state.photo_result
        if not bundle or bundle["report"]["profile_id"] != profile_id or image_bytes is None:
            return
        report = bundle["report"]
        if report["image_digest"] != hashlib.sha256(image_bytes).hexdigest():
            return
        st.divider()
        st.caption("本次分析时间：" + parse_time(report["created_at"]).strftime("%Y-%m-%d %H:%M") + " · 问题：" + (report["question"] or "观察照片中的可见细节"))
        st.markdown("**画面识别 · 待你核对**")
        st.write(report["vision"]["summary"])
        for item in report["vision"]["observations"]:
            st.markdown("- " + item)
        if report["vision"]["uncertainties"]:
            st.caption("照片里还无法确认：" + "；".join(report["vision"]["uncertainties"]))
        if report["online_requested"]:
            st.caption(f'本次找到 {len(report["online_sources"])} 份相关联网参考。')
            if not report["online_sources"]:
                st.warning("本次未获得相关联网资料，不能把分析视为已联网查证。下方仍可查看本地记录和资料。")
        if report["assessment"]:
            st.markdown("**结合记录与资料的分析**")
            st.markdown(report["assessment"])
        if report["assessment_error"]:
            st.error("综合分析未完成：" + report["assessment_error"])
        with st.expander("核对这次查到的来源", icon=":material/travel_explore:"):
            for source in report["online_sources"]:
                st.link_button(f'[{source["reference_id"]}] {source["title"]}', source["url"], icon=":material/open_in_new:")
                st.caption(source["location"] + " · 获取时间：" + source["fetched_at"])
                st.write(source["preview"])
            for source in report["local_sources"]:
                st.markdown(f'**[{source["reference_id"]}] 本地资料**')
                source_cards([source])
            for source_status in report["online_status"]:
                if source_status["status"] != "success":
                    st.caption(source_status["source"]["title"] + "：" + ("已读取，但没有相关片段" if source_status["status"] == "no_match" else "获取失败 · " + source_status.get("error", "")))
        with st.expander("这次使用了哪些个体记录", icon=":material/history:"):
            st.json(report["history"], expanded=False)
        actions = st.columns(2)
        with actions[0]:
            if st.button("整理成待确认的观察记录", key="photo_to_record", disabled=st.session_state.pending is not None, icon=":material/edit_note:") and st.session_state.pending is None:
                draft = make_draft(profile_id, observation_event(report))
                st.session_state.pending = draft
                st.session_state.draft_attachments[draft["token"]] = bundle
                st.session_state.flash = "已生成图片观察草稿，请核对内容与实际拍摄时间后再保存。"
                st.rerun()
        with actions[1]:
            if st.button("保存图片与分析报告", key="save_photo_report", icon=":material/save:"):
                try:
                    target = save_report(report, bundle["image"], ROOT / "exports")
                    st.success("已保存到：" + str(target))
                except (ValueError, OSError) as error:
                    st.error(str(error))


def companion_page() -> None:
    left, right = st.columns([2.3, 1], gap="large")
    with right:
        with st.container(border=True):
            st.caption("我们的共同记录")
            st.metric("已经留下", f"{len(events)} 件小事")
            st.caption(f'最近 7 天，有 {stats["recorded_days"]} 天留下记录。')
            if events:
                st.markdown("**最近的一件**")
                st.caption(parse_time(events[0]["occurred_at"]).strftime("%m 月 %d 日 · %H:%M"))
                st.write(brief(events[0]))
            else:
                st.write("第一件小事，等你来写。")
            st.button("手动记一笔", key="manual_record", on_click=blank_card, args=(profile_id,), width="stretch", icon=":material/edit_note:")
        if followups:
            with st.container(border=True):
                st.caption("还记得上次…")
                st.write(followups[0]["question"])
    with left:
        if not st.session_state.messages:
            with st.chat_message("assistant", avatar="🦎"):
                st.write(f'我在，今天也一起照顾{profile["name"]}。你负责现场的小发现，我帮你整理、查资料，也记住我们共同的经历。')
            suggestions = {
                "整理一条喂食记录": "帮我整理一条喂食记录，请先问我实际投喂数量、观察进食情况和发生时间。",
                "一起看看这周": "这周和上周的进食记录有什么变化？",
                "回顾共同的小事": "帮我整理最近7天的成长手账。",
            }
            selected = st.pills("可以从这里开始", list(suggestions), key="suggestion", selection_mode="single", disabled=not model_ready)
            if selected:
                handle_message(suggestions[selected])
        for message in st.session_state.messages[-14:]:
            with st.chat_message(message["role"], avatar="🦎" if message["role"] == "assistant" else None):
                st.markdown(simplified(message["content"]))
                if message.get("traces"):
                    with st.expander(f'这次做了 {len(message["traces"])} 步 · 查看依据', icon=":material/account_tree:"):
                        for step in message["traces"]:
                            st.markdown(f'**{step["tool"]}**')
                            st.json({"输入": step["arguments"], "实际结果": step["result"]}, expanded=False)
                if message.get("sources"):
                    with st.expander("这次翻到的资料", icon=":material/menu_book:"):
                        source_cards(message["sources"])
        record_editor()
        if not model_ready:
            st.info("填写左侧模型配置后，就可以和搭子对话。你也可以先手动记录实际发生的小事。")
        prompt = st.chat_input("刚发生了什么？也可以问问过去的小事。", key="chat", max_chars=4000, submit_mode="disable", disabled=not model_ready)
        if prompt:
            handle_message(prompt)
        with st.expander("说给搭子听", icon=":material/mic:"):
            st.caption("点击麦克风开始录音，说完一句话后停止，再识别成简体中文。先核对文字，再发送；录音只在内存中处理。")
            audio = st.audio_input("录一小段话", key=f"voice_audio_{profile_id}", sample_rate=16000,
                                   help="请确认选中了正在使用的麦克风。录音后可先回听，再识别。")
            enhance = st.checkbox("增强小声录音", value=True, key="enhance_voice", help="自动提高较轻录音的音量；环境噪声较大时可关闭。")
            transcribe_model = st.text_input("语音转写模型", value="whisper-1", key="transcribe_model")
            if audio is not None:
                digest = profile_id + ":" + hashlib.sha256(audio.getvalue()).hexdigest()
                if st.session_state.voice_audio_digest != digest:
                    st.session_state.transcript = ""
                    st.session_state.voice_audio_digest = digest
            if st.button("识别成简体中文", key="transcribe", disabled=not model_ready or audio is None) and audio is not None:
                st.session_state.transcript = ""
                try:
                    client = make_client(config)
                    with st.spinner("正在听这段话…"):
                        text, gain = transcribe_audio(client, audio.getvalue(), transcribe_model, profile["name"], enhance)
                    st.session_state.transcript = text
                    st.caption("已转为简体中文，请核对数量、否定词和时间。" + ("本次已增强较轻的录音。" if gain > 1.1 else ""))
                except Exception as error:
                    st.error(safe_error(error, config["api_key"] if config else ""))
            st.text_area("核对转写内容（简体中文）", key="transcript", placeholder="识别后可以先修改，确认无误再发送。")
            if st.button("把这段话告诉搭子", key="send_transcript", disabled=not model_ready or not st.session_state.get("transcript")):
                handle_message(st.session_state.transcript)
        photo_analysis_panel()


def timeline_page() -> None:
    st.subheader("慢慢积累，都是共同的日子", anchor=False)
    metrics = st.columns(3)
    metrics[0].metric("共同记录", len(events), border=True)
    metrics[1].metric("最近 7 天有记录", f'{stats["recorded_days"]} 天', border=True)
    weights = [e for e in reversed(events) if e["kind"] == "weight"]
    metrics[2].metric("最近实测体重", f'{weights[-1]["weight_g"]:g} g' if weights else "还没记录", border=True)
    st.caption("这些数字描述已确认的记录。没有记录的日子，不代表没有照护。")
    with st.expander("看看体重记录"):
        if len(weights) >= 2:
            frame = pd.DataFrame([{"时间": parse_time(e["occurred_at"]), "实测体重（g）": e["weight_g"]} for e in weights]).set_index("时间")
            st.line_chart(frame, color="#437561", height=200, alt="已确认体重记录随时间变化的折线图")
        else:
            st.write("积累两次实测体重后，这里会出现变化曲线。")
    with st.container(border=True):
        st.markdown("**写一页我们的手账**")
        days = st.segmented_control("回顾多久", [7, 30], default=7, required=True, key="journal_days", format_func=lambda value: f"最近 {value} 天") or 7
        if not model_ready:
            st.caption("连接模型后，可以根据你的真实记录整理手账。")
        if st.button("一起整理手账", key="generate_journal", type="primary", icon=":material/auto_stories:", disabled=not model_ready):
            helper = Agent(store, library, profile_id)
            try:
                with st.spinner("正在翻我们的记录…"):
                    material = helper.call("make_journal", {"days": days})
                    text = helper.respond("请仅根据以下程序查询到的资料写一篇简短、温和的共同手账。保留日期、统计口径和记录ID，不增加新经历。资料：" + json.dumps(material, ensure_ascii=False), [], config)
                st.session_state.journal = {"text": text, "profile_id": profile_id, "material": material}
            except Exception as error:
                st.error(safe_error(error, config["api_key"] if config else ""))
        journal = st.session_state.journal
        if journal and journal["profile_id"] == profile_id:
            st.markdown(journal["text"])
            with st.expander("这页手账来自哪些记录", icon=":material/fact_check:"):
                st.json(journal["material"]["statistics"])
                for item in journal["material"]["events"]:
                    st.caption(f'{parse_time(item["occurred_at"]).strftime("%m月%d日")} · {item["id"][:8]} · {brief(item)}')
            if st.button("保存这页手账到项目文件夹", key="save_journal", icon=":material/save:"):
                destination = ROOT / "exports" / f'手账_{profile_id}_{now().strftime("%Y%m%d_%H%M%S")}.md'
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text(journal["text"], encoding="utf-8")
                st.success(f"已保存：{destination}")
    filters = st.columns([1, 1, 2])
    period = filters[0].selectbox("时间范围", ["全部", "最近 7 天", "最近 30 天"], key="timeline_period")
    kind = filters[1].selectbox("记录类型", ["全部", *KINDS], format_func=lambda value: KINDS.get(value, value), key="timeline_kind")
    query = filters[2].text_input("找一件小事", key="timeline_query", placeholder="例如：探头、蟋蟀、躲避屋")
    selected_events = store.events(profile_id, None if period == "全部" else (7 if "7" in period else 30))
    selected_events = [e for e in selected_events if (kind == "全部" or e["kind"] == kind) and (not query or query in e["note"] + e.get("food", ""))]
    if not selected_events:
        st.info("还没找到对应的小事，可以换个关键词，或先留下一条记录。")
    for event in selected_events[:50]:
        with st.container(border=True):
            st.caption(f'{parse_time(event["occurred_at"]).strftime("%Y年%m月%d日 · %H:%M")}  /  {KINDS[event["kind"]]}  /  已确认 · 版本 {event["revision"]}')
            st.markdown(f'**{brief(event)}**')
            if event["note"] != brief(event):
                st.write(event["note"])
            if event.get("photo"):
                photo_path = ROOT / "data" / event["photo"]
                if photo_path.is_file():
                    st.image(str(photo_path), width=400, alt=event["note"] or "主人为这次记录附上的照片")
            st.button("更正这条记录", key=f'edit_{event["id"]}', on_click=begin_edit, args=(profile_id, event["id"]), icon=":material/edit:")
    if len(selected_events) > 50:
        st.caption("当前展示最近 50 条，可缩小时间范围或使用关键词。")
    if st.button("导出当前档案和全部记录", key="export_profile", icon=":material/folder_zip:"):
        destination = ROOT / "exports" / f'档案_{profile_id}_{now().strftime("%Y%m%d_%H%M%S")}.json'
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps({"profile": profile, "events": events, "followups": followups}, ensure_ascii=False, indent=2), encoding="utf-8")
        st.success(f"已保存：{destination}")


def bookshelf_page() -> None:
    st.subheader("有依据，也留得下疑问", anchor=False)
    st.write("先翻资料，再一起讨论。物种资料和主人笔记会分别注明来源。")
    st.caption(library.index_status())
    query = st.text_input("今天想查什么", key="knowledge_query", placeholder="例如：蜕皮、饮水，或怎样理解进食记录")
    if st.button("翻翻小书架", key="search_knowledge", type="primary", icon=":material/search:"):
        try:
            client = make_client(config) if model_ready and library.index_file.exists() else None
            with st.spinner("正在找相关段落…"):
                st.session_state.book_results = library.search(query, client)
        except Exception as error:
            st.error(safe_error(error, config["api_key"] if config else ""))
    results = st.session_state.get("book_results")
    if results is not None:
        st.caption(f'本次使用：{results["method"]}；相似度不是结论正确率。')
        if results["matches"]:
            source_cards(results["matches"])
        else:
            st.info("没有找到足够相关的内容。换一个具体说法，或补充可核对的资料。")
    else:
        source_cards(library.records()[:7])
    with st.expander("把自己的资料放上书架", icon=":material/library_add:"):
        st.caption("导入在本机完成。主人资料会标为未经专业审核。扫描 PDF 需要先做 OCR。")
        upload = st.file_uploader("选择 PDF / TXT / MD", type=["pdf", "txt", "md"], key="knowledge_upload")
        if st.button("加入本地书架", key="import_knowledge", disabled=upload is None) and upload is not None:
            try:
                count = library.add_document(upload.name, upload.getvalue())
                st.success(f"已加入 {count} 个资料片段。")
            except Exception as error:
                st.error(str(error)[:250])
        st.text_input("Embedding 模型", value="text-embedding-3-small", key="embedding_model", persist_state="session")
        st.caption("可选：连接模型后建立语义索引，会把书架文字发送到所填平台的 Embedding 接口并产生相应调用费用。资料变化后需重建。")
        if st.button("建立 / 重建语义索引", key="build_index", disabled=not model_ready):
            try:
                with st.spinner("正在建立语义索引…"):
                    count = library.build_index(make_client(config), st.session_state.embedding_model)
                st.success(f"{count} 个片段已建立索引，重启后仍可使用。")
            except Exception as error:
                st.error(safe_error(error, config["api_key"] if config else ""))


if st.session_state.view == "一起照顾":
    companion_page()
elif st.session_state.view == "成长时间线":
    timeline_page()
else:
    bookshelf_page()
st.divider()
st.caption("你带来现场的小发现，我帮你记住、查证和回顾。  ·  养爬搭子")
