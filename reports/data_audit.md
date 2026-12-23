# 数据说明书（自动审计摘要）

- 数据源：`data/` 六份原始合成 CSV，未改动；本文件由 `python scripts/data_audit.py` 生成。
- 规模：320 用户 × 60 内容，5290 条交互（唯一交互 5290，密度 0.2755），900 条文本，971 条社交边，5290 条情境记录。
- 交互噪声标记 is_noise=1：264 条（5.0%）；action 分布：{'click': 3987, 'collect': 1303}。
- 每用户交互数：min 0，median 11，mean 16.53，max 60；0 历史用户 1 人，<3 历史 10 人（长尾分布）。
- 文本标签：{'abuse': 170, 'ad': 190, 'normal': 400, 'privacy': 140}；标注来源：{'groupA': 824, 'groupB': 76}。
- 社交网络：971 条边、平均度 6.07、最大度 15、孤立用户 0 人；权重均值 0.646。
- D4 对齐检查（逐行 user/item/hour）：True。注意 `is_weekend` 实际由 hour≥18 生成（生成器命名如此），表示是否晚间，不应当作真实周末特征使用；本审计未改数据。

## 数据文件 SHA-256

| 文件 | bytes | SHA-256 |
|---|---:|---|
| context.csv | 120032 | `67708ff7f4120ab428987fe3d02fad854794716631f2e0b43dbcf677c5cf4196` |
| interactions.csv | 279584 | `86c6c97d1f36d96a02ba6bc39996f5c75fae86b569fe4a3b950b5ecccc2da360` |
| items.csv | 2466 | `63cf5fabc55de74fe306e033009056f263b8550a2b540b8ad31dad13d4740bc0` |
| social.csv | 18366 | `86d9cfbc2f4819fc5532a7779cef3a5369246e7dde2675358f1fdd34da958392` |
| texts.csv | 60110 | `850f763e6ab38ba1f661aec85151ae0f9a98d7b53953feb1e50211d5163d1815` |
| users.csv | 11202 | `993e92ec47922f6ab0e39e4cb3769000499f8d641f027276cb15776b470d5341` |

完整分组统计见 `data_audit.json`。
