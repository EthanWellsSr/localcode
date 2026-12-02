import argparse
import sys

from .store import Store


def format_task(task):
    return f"[{'x' if task.done else ' '}] {task.id}. {task.title}"


def main(argv, store_path, out=None):
    out = out or sys.stdout
    parser = argparse.ArgumentParser(prog="todo")
    sub = parser.add_subparsers(dest="command", required=True)
    add = sub.add_parser("add")
    add.add_argument("title")
    sub.add_parser("list")
    done = sub.add_parser("done")
    done.add_argument("id", type=int)
    args = parser.parse_args(argv)

    store = Store(store_path)
    if args.command == "add":
        task = store.add(args.title)
        print(f"Added {task.id}", file=out)
    elif args.command == "list":
        for task in store.load():
            print(format_task(task), file=out)
    elif args.command == "done":
        store.complete(args.id)
        print(f"Completed {args.id}", file=out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], "todo.json"))
