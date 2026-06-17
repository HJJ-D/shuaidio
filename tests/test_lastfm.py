"""last.fm CF 客户端的纯函数单测（归一化 / CJK）。

只测无网络无 DB 的确定性逻辑——它们是缓存键与库内匹配的基础，回归会静默压低
deep_discover 的命中率（CJK 罗马化错配那类坑），所以单独守住。
HTTP / 缓存路径靠手动 smoke 验证（见 docs/external_rec_cf.md §9）。
"""

from __future__ import annotations

from src.services.recommendation.lastfm import has_cjk, normalize


def test_normalize_strips_noise():
    assert normalize("The Weeknd (feat. X)") == "weeknd"
    assert normalize("  Holocene  ") == "holocene"
    assert normalize("Mr. Brightside") == "mr brightside"
    # 大小写 + 多余空格归一到同一键（缓存命中的前提）
    assert normalize("Jay Chou") == normalize("  jay chou ")


def test_normalize_preserves_cjk_and_kana():
    # 原 bug：假名/谚文被删光，导致 CJK 标题匹配失效。这里确保保留。
    assert normalize("半島鐵盒") == "半島鐵盒"
    assert normalize("生きていたんだよな") == "生きていたんだよな"  # 含假名，整串保留
    assert normalize("환상") == "환상"  # 谚文保留


def test_has_cjk():
    assert has_cjk("半島鐵盒")              # 汉字
    assert has_cjk("生きていたんだよな")      # 含假名
    assert has_cjk("환상")                  # 谚文
    assert not has_cjk("Holocene")
    assert not has_cjk("")
