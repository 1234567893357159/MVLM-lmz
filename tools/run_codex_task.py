#!/usr/bin/env python3
"""Send a task file to Codex at a configurable interval."""

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path
import re
import shutil
import subprocess
import time


def record(report, label, content):
    fence = '`' * max(3, 1 + max(map(len, re.findall(r'`+', content)), default=0))
    newline = '' if content.endswith('\n') else '\n'
    report.write(f'### {label}\n\n{fence}text\n{content}{newline}{fence}\n\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task_file', type=Path, help='UTF-8 text sent to Codex on each run')
    parser.add_argument('--interval-minutes', type=int, default=20)
    parser.add_argument('--model', default='gpt-6-luna')
    parser.add_argument('--log-file', type=Path, default=Path('codex_runs.md'),
                        help='Markdown file for prompts and replies')
    args = parser.parse_args()
    if args.interval_minutes < 1:
        parser.error('--interval-minutes must be at least 1')
    if args.log_file.resolve() == args.task_file.resolve():
        parser.error('the task file and log file must be different')
    codex = shutil.which('codex')
    if not codex:
        parser.error('codex was not found on PATH')

    interval = args.interval_minutes * 60
    command = [
        codex, '--ask-for-approval', 'never', 'exec',
        '--model', args.model, '--sandbox', 'read-only', '--ephemeral',
        '--ignore-user-config', '--skip-git-repo-check', '-',
    ]
    beijing = timezone(timedelta(hours=8))

    with args.log_file.open('a', encoding='utf-8', buffering=1) as report:
        while True:
            next_run = time.monotonic() + interval
            stamp = datetime.now(beijing).isoformat(timespec='seconds')
            report.write(f'\n## {stamp} · {args.model}\n\n')
            try:
                task = args.task_file.read_text(encoding='utf-8')
                if not task.strip():
                    raise ValueError('任务文件为空')
                record(report, '发送内容', task)
                result = subprocess.run(command, input=task, stdout=subprocess.PIPE,
                                        encoding='utf-8', errors='replace', timeout=160)
                record(report, 'Codex 回复', result.stdout or '（无输出）')
                if result.returncode:
                    report.write(f'Codex CLI 退出码：{result.returncode}\n')
            except subprocess.TimeoutExpired as error:
                partial = (error.stdout or b'').decode('utf-8', errors='replace')
                record(report, 'Codex 回复', partial or '（超时，无输出）')
                report.write('本轮 Codex 调用超时。\n')
            except (OSError, ValueError) as error:
                report.write(f'本轮未成功发送：{error}\n')
            time.sleep(max(0, next_run - time.monotonic()))


if __name__ == '__main__':
    main()
