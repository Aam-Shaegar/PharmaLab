def publish_report_files(draft, output):
    backup = draft.parent / "previous"
    backup.mkdir()
    installed = []
    try:
        for path in sorted(draft.iterdir()):
            destination = output / path.name
            if destination.exists():
                destination.replace(backup / path.name)
            path.replace(destination)
            installed.append(destination)
    except OSError:
        for path in reversed(installed):
            path.replace(draft / path.name)
        for path in backup.iterdir():
            path.replace(output / path.name)
        raise
