import os
from pathlib import Path
from roboflow import Roboflow


def main() -> None:
    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        raise RuntimeError("ROBOFLOW_API_KEY environment variable is not set.")

    rf = Roboflow(api_key=api_key)
    workspace_slug = "zaviyal-hotmail-com"

    ws = rf.workspace(workspace_slug)
    print("Workspace loaded:", workspace_slug)
    print("Projects in workspace:", ws.projects())

    base_dir = Path(__file__).resolve().parent

    # Update version numbers or add extra workspace projects as needed
    datasets = [
        (
            workspace_slug,
            "cars-dataset-pakistan-wm13p",
            1,
            "yolov8",
            base_dir / "datasets" / "cars_pakistan",
        ),
        (
            workspace_slug,
            "license-plate-reader-ocr-gqcve-gynjf",
            1,
            "yolov8",
            base_dir / "datasets" / "plates",
        ),
        (
            workspace_slug,
            "highway-classification-p8i1y",
            1,
            "yolov8",
            base_dir / "datasets" / "highway_cls",
        ),
    ]

    workspaces = {workspace_slug: ws}

    for workspace, project, version, fmt, dest in datasets:
        dest_str = str(dest)
        print(f"\n--- Downloading {workspace}/{project} v{version} ({fmt}) -> {dest_str} ---")
        try:
            current_ws = workspaces.get(workspace)
            if current_ws is None:
                current_ws = rf.workspace(workspace)
                workspaces[workspace] = current_ws

            proj = current_ws.project(project)
            ds = proj.version(version).download(fmt, location=dest_str)
            print("Saved to:", ds.location)
        except Exception as exc:
            print(f"Failed for {workspace}/{project} v{version}: {exc}")


if __name__ == "__main__":
    main()
