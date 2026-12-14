"""Reject incomplete or stale data at downstream entry points."""
import json
from pathlib import Path
from datetime import datetime

root=Path(__file__).resolve().parent/'results'

def status(name):
    path=root/(name+'_status.json')
    return json.loads(path.read_text(encoding='utf8')) if path.is_file() else {}

def require_current(evaluation=False):
    train=status('training')
    if train.get('status')!='completed':
        raise SystemExit('Training has not completed. Refusing to read stale weights or metrics.')
    if (root/'split.json').stat().st_mtime>datetime.fromisoformat(train['start']).timestamp():
        raise SystemExit('The split changed after this training run started.')
    if evaluation:
        check=status('evaluation')
        if check.get('status')!='completed' or check['start']<train['updated']:
            raise SystemExit('Run the current evaluation before reading evaluation outputs.')
    return train['start']

