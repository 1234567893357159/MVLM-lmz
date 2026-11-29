# 定时向 Codex CLI 发送任务

`tools/run_codex_task.py` 按指定间隔读取一份 UTF-8 任务文本，通过标准输入交给 `codex exec`。每次发送的原文和收到的回复都会追加到本地 Markdown 文件。脚本只用 Python 标准库，运行前需安装 Codex CLI，将 `codex` 加入 `PATH`，并在运行机器上登录。

在仓库根目录运行下面的示例。按需要替换任务文本，不必修改 Python 脚本。

```bash
mkdir -p output/codex-task
printf '%s\n' '请用中文报告当前目录的 Git 工作区状态。' > output/codex-task/task.txt

python tools/run_codex_task.py \
  --model gpt-6-luna \
  --interval-minutes 20 \
  --log-file output/codex-task/runs.md \
  output/codex-task/task.txt
```

| 参数 | 含义 |
| --- | --- |
| 任务文本文件 | 必填。每轮发送前重新读取，保存文本后下一轮即生效。 |
| `--model` | 当前账号可用的 Codex 模型 ID，默认 `gpt-6-luna`。 |
| `--interval-minutes` | 两轮开始时间之间的目标间隔，单位为分钟，默认 20，最小为 1。 |
| `--log-file` | Markdown 日志路径，默认当前目录下的 `codex_runs.md`。日志不能与任务文件相同，父目录须事先存在。 |

脚本启动后立即发送第一轮。每轮启动一次独立的临时 Codex 会话，在脚本启动时所在的目录执行。调用正常完成时，下一轮扣除本轮耗时再等待。若一轮超过设定间隔，下一轮会在本轮结束后开始。单次调用最多等待 160 秒；失败或超时会写入记录，后续轮次仍会执行。

每条 Markdown 记录包括北京时间、模型、实际发送的任务和 CLI 返回的回复。日志按追加方式保存，重新启动脚本后仍可查看旧记录。前台运行时可按 `Ctrl+C` 停止。运行记录可能含有任务原文和项目资料，请放在本地输出目录，避免把记录提交到 Git。

CLI 以只读沙箱和无人值守审批策略运行。能否执行任务里的文件或进程检查，取决于本机的沙箱支持和 Codex 权限。若模型报告容器无法创建隔离命名空间，说明任务已送达，但命令没有执行成功。脚本只负责发送和记录，不根据回复操作训练或评测。
