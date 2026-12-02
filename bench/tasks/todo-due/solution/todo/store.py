import json
from pathlib import Path

from .models import Task


class Store:
    """Tasks saved as a JSON list in one file."""

    def __init__(self, path):
        self.path = Path(path)

    def load(self):
        if not self.path.exists():
            return []
        return [Task.from_dict(row) for row in json.loads(self.path.read_text(encoding="utf-8"))]

    def save(self, tasks):
        self.path.write_text(json.dumps([t.to_dict() for t in tasks], indent=2), encoding="utf-8")

    def add(self, title, due=None):
        tasks = self.load()
        task = Task(id=max((t.id for t in tasks), default=0) + 1, title=title, due=due)
        tasks.append(task)
        self.save(tasks)
        return task

    def complete(self, task_id):
        tasks = self.load()
        for task in tasks:
            if task.id == task_id:
                task.done = True
                self.save(tasks)
                return task
        raise KeyError(task_id)
