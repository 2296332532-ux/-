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
| context.csv | 114741 | `eee2f11e0178538128894830319dd27e4c487da53d31b02ea6c0eaa6d4e1fea5` |
| interactions.csv | 274293 | `fb8ef5148673cf38b99b1c41175ea1d11d35d34d044e17fac17fe4064dc8d0c5` |
| items.csv | 2405 | `9621ed782d01e1c6b9997c147de29192dcfafb28aabd145d891bca7c558723c2` |
| social.csv | 17394 | `998f0ef86fec77301c3bbb0f4697982cec56633f6fa6283a128e850192a87643` |
| texts.csv | 59209 | `e12c3388f1b6e631ca9479a31b616b6dad3a85d5ac996c2202421e75608cb584` |
| users.csv | 10881 | `4fcd10eefb8dc15cacf7d5476e025627ce8bd39a486a8f38d826248d6c01dd85` |

完整分组统计见 `data_audit.json`。
