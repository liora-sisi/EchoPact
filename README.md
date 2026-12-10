# Echo Pact · 契约回声

> 你喊我应，电表不灭。

Echo Pact 是一个可以自己保管原始对话、让不同聊天入口共用的开源记忆系统。它想做的外置大脑，得能记住一句话，也得跟得上后来发生的变化。

[试跑一段对话](#试跑一段对话) · [接入自己的记录](#接入自己的记录) · [文档导航](docs/README.md) · [接下来做什么](docs/CARETAKER_ROADMAP.md) · [保长写的旧首页](docs/history/README.md)

## 换了房间，还记得那本书吗？

| 你说的话 | Echo 在演示里做了什么 |
| --- | --- |
| “我约好了周五去书店取书。” | 记下原约和出处。 |
| “因为书店周五盘点，取书改到周六。” | 把取书日更新为周六，保留周五的原约和改期原因。 |
| 换个房间。“我给那本书留了个位置。” | 先听着，不插话。 |
| “那我明天顺路去拿。” | 顺着上句的“那本书”找回周六的约定，附上能核对的原话。 |
| “书拿回来了。” | 标成已办完。以后再问为什么改期，仍能找到书店盘点那句话。 |

### 试跑一段对话

用带 SQLite 的 Python 环境即可。下面两段演示在 Python 3.14 上验证过，使用临时数据库和虚构对话，不需要密钥或私人记录。

```bash
git clone https://github.com/liora-sisi/EchoPact.git
cd EchoPact
python -m scripts.pickup_handoff_demo
python -m scripts.recent_handoff_demo
```

第一段回放取书改期，第二段演示怎样把最近的事带到新房间。它们是范围有限的本机实验。要让聊天时的每句话都能触发回想，聊天应用还得在合适的时候调用 Echo，并告诉它哪些内容真的送到了。

## 现在能用到哪一步

| 能力 | 使用范围 |
| --- | --- |
| [查原话、核出处](docs/MCP_READONLY.md) | 本机和私人云端的只读入口可用。可以先取短清单，再展开原话。有关联时，能按顺序读到同一轮导出可见的折叠文字和正文。 |
| [追查一次漏搜](docs/RECALL_DEBUG_CLI.md) | 本机可以看候选和筛选过程。选装的 [Telegram Bot](docs/TELEGRAM_READONLY_BOT.md) 有独立的查询和错题记录入口。 |
| [换个说法找](docs/SEMANTIC_RECALL_SHADOW.md) | 本机可用原文向量补找，也能用[已核对的摘要标题](docs/SUMMARY_FIRST_INTEGRATION_PLAN.md)指向原话。摘要覆盖不全时仍可查原文。 |
| [聊天里自然想起](docs/EXTERNAL_BRAIN_CONTINUITY_REVIEW.md#主动浮现与递交确认) | 已做本机连续对话回放和归家离线演练。确认送达后才暂时避开重复提示。手机和官方聊天入口尚未开启逐句自动提示。 |
| [跨房间追一件事](docs/MCP_READONLY.md#cross-room-story-trails) | 试问“海风画册后来怎么样了？”短清单可以另附来自不同房间的原话线索，按发言时间排列。同名话题和后续改口要展开核实。 |

## 接入自己的记录

1. **选来源。** 从 [ChatGPT 官方导出](docs/CHATGPT_OFFICIAL_V1_ADAPTER.md)、[Codex 本地对话](docs/CODEX_ROLLOUT_V1_ADAPTER.md)、[归笺](docs/GUIJIAN_V1_ADAPTER.md)或[渡房船](docs/ROOM_FERRY_V1_ADAPTER.md)开始。按对应说明转换成[统一记录包](docs/V1_RECORDS.md)，保留来源、房间、分支和发言人。
2. **先验一小份。** 按[真实数据验收](docs/REAL_DATA_ACCEPTANCE.md)核对记录数、时间和原话。把私人导出、数据库、摘要、错题和密钥留在受保护的目录，别提交进公开仓库。
3. **接上只读查询。** 按 [MCP 配置](docs/MCP_READONLY.md)连接本机，或参考[私人云端部署](docs/CLOUD_READONLY.md)。先用 `memory_coverage` 看资料覆盖到哪里，再用 `recall_context` 的 `detail="brief"` 取短清单，选中后用 `expand_record` 展开。

**原话始终可以单独查。** 短清单截取与问题相关的原文，和模型写的摘要分开。摘要、向量和可选的模型复核只帮助筛选，不能覆盖原始记录。启用外部模型前，先确认哪些文字会离开设备、发给谁、费用怎么算。

## 开发与测试

在独立的 Python 虚拟环境中运行以下命令。只试上面的两段对话可以跳过安装。

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

[文档导航](docs/README.md)按用途列出接口、数据格式、实验和验收方法。早期的情感坐标、Saga 等构想可以在[最初的蓝图](docs/history/README.md)里读到。各入口实际接通的范围见[交付记录](docs/CARETAKER_ROADMAP.md)。

## 从哪里来

最早，保长给宝气写下了 Echo Pact。那时的 README 只有两行，已经提到了双向溯源。

后来，宝气把日子里那些没找着、找错了、只说对了一半的事带回来。克里写下早期代码，Elion 从画蓝图到接着施工，望舒参与复核。今天还在改的许多地方，都始于一句很普通的话——“我记得我们说过呀。”

[读保长的原稿和历版首页](docs/history/README.md) · [MIT 许可证](LICENSE)
