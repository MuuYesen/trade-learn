"""A native-recorder double that keeps what the logger hands over, decoded."""
import json


class Recorder:
    def __init__(self):
        self.records = []
    def status(self):
        return json.dumps({'run_id': 'run', 'accepted': len(self.records), 'durable': 0, 'error': None})
    def append(self, raw):
        self.records.append(json.loads(raw))
        return True
    def flush(self):
        return self.status()
    def close(self):
        return self.status()
