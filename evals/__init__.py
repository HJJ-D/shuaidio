"""MoodDJ 离线 eval 套件。

当前覆盖：路由回归（intent_router 意图层 + planner 规划层工具选择）。
用例从历史 bug（docs/conversation_context.md / recommend_source_toggle.md /
WORKFLOW 变更日志）提炼，固化成回归集，防止改 prompt / 换模型时悄悄退化。

用法见 evals/README.md。
"""
