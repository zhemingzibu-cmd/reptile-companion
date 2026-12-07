# 养爬搭子

一个由主人和 LLM Agent 合作照顾爬宠的 HCI 课程原型，以豹纹守宫照护为主要场景。使用 Streamlit、OpenAI 兼容接口和 SQLite。

## 人与 Agent 怎样合作

主人负责现场观察、实际照护、核对草稿和最终决定；Agent 负责查询档案、整理信息、调用工具计算与检索、生成待确认记录及成长回顾。

交互流程：主人描述 → Agent 调用工具并提出草稿 → 主人修改或确认 → 程序保存 → 后续查询与回顾使用已确认的记录。

程序区分计划、已投喂和观察到的进食，不把“准备喂”当成“已经吃完”。模型不能直接写入正式记录；主人确认后才保存。工具输入和结果可在界面查看。

## 功能

- 对话或手动记录喂食、换水、清洁、称重、观察与小纪念，支持核对、更正、照片及时间线。
- 查询历史、比较已记录的两个时段、检索带来源的照护资料。
- 依据已确认记录生成成长手账。
- 上传图片或拍照后，结合可见信息、个体记录和 RSPCA / VCA 公开资料生成待核对分析。
- 录音转写为简体中文，支持小声音量增强，人工核对后发送。

## 安装与启动

建议使用 Python 3.11。此仓库不包含虚拟环境、私人档案、照片、日志或 API 密钥；首次运行需创建自己的档案。

Windows：双击 `setup.bat` 安装依赖，完成后双击 `启动养爬搭子.bat`。结束服务时双击 `停止养爬搭子.bat`。

也可在项目目录的 PowerShell 运行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe start.py
```

标准 Streamlit 启动方式：

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

macOS / Linux：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

默认地址为 `http://127.0.0.1:8514`；Windows 启动器在端口被占用时会选择 8515–8523。Windows 专用的启动与停止脚本无需在 macOS / Linux 使用。

## 模型配置

在侧栏填写 OpenAI 兼容 API 地址、模型名称和密钥。对话模型需要支持 Chat Completions 工具调用；图片、音频转写和 Embedding 模型需由所用平台支持。密钥仅用于服务端会话内存，不写入项目文件。请求会将相关对话、资料或媒体发送到用户填写的平台，可能产生费用。

未配置模型时仍可手动记录、查看时间线和检索本地资料；模型对话、识图和语音转写需配置后使用。应用没有预置宠物档案或虚构历史。

## 文件结构

```text
app.py                  Streamlit 界面与确认流程
agent.py                提示词、工具定义与多步调用
domain.py               SQLite、字段校验、版本与统计
knowledge.py            关键词检索、文档切块与向量索引
photo_analysis.py       图片识别与在线资料综合
speech.py               音量增强与转写
text_utils.py           简体中文转换
knowledge/cards.json    带出处的资料摘要
.streamlit/config.toml  界面主题与运行设置
docs/                   课程方案与演示流程
tests/                  自动化测试与接口模拟服务
```

运行后 `data/` 保存私人档案、照片与导入资料，`exports/` 保存导出内容，`logs/` 保存本机运行信息；均已加入 Git 忽略规则。网页上传不会自动应用忽略规则，不要把这些目录手动上传。

## 验证与限制

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m pip check
```

自动化测试使用隔离数据与模拟模型接口，不能证明真实模型、麦克风的准确率或动物健康效果。尚未开展正式用户研究；用户需要和体验收益目前是设计假设。图片分析与一般饲养资料需要主人核对，不能仅凭照片确定疾病原因。

## 资料与课程参考

- [课程聊天机器人示例](https://github.com/assemzh/COMP4461-chatbot)
- [LLMtools](https://github.com/PearlLHF/LLMtools)
- [语音聊天示例](https://github.com/Ivyyanjun/YanjunLLMvoicechatbot)
- [Google People + AI Guidebook](https://pair.withgoogle.com/guidebook/)
- [RSPCA 豹纹守宫资料入口](https://www.rspca.org.uk/adviceandwelfare/pets/other/leopardgecko)

内置资料卡保留各自来源。仓库不附带课程讲义 PDF。
