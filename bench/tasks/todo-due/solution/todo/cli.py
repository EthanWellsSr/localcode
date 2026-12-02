import argparse
import datetime
import sys

from .store import Store


def format_task(task):
    due = f" (due {task.due})" if task.due else ""
    return f"[{'x' if task.done else ' '}] {task.id}. {task.title}{due}"


def main(argv, store_path, out=None):
    out = out or sys.stdout
    parser = argparse.ArgumentParser(prog="todo")
    sub = parser.add_subparsers(dest="command", required=True)
    add = sub.add_parser("add")
    add.add_argument("title")
    add.add_argument("--due")
    listing = sub.add_parser("list")
    listing.add_argument("--overdue", action="store_true")
    done = sub.add_parser("done")
    done.add_argument("id", type=int)
    args = parser.parse_args(argv)

    store = Store(store_path)
    if args.command == "add":
        task = store.add(args.title, args.due)
        print(f"Added {task.id}", file=out)
    elif args.command == "list":
        today = datetime.date.today().isoformat()
        for task in store.load():
            if args.overdue and (task.done or not task.due or task.due >= today):
                continue
            print(format_task(task), file=out)
    elif args.command == "done":
        store.complete(args.id)
        print(f"Completed {args.id}", file=out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], "todo.json"))
