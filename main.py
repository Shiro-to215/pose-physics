from __future__ import annotations

import argparse
from pathlib import Path

import webview

from src.bridge.api import WorkbenchBridge


def main() -> None:
    parser = argparse.ArgumentParser(description="骨格物理量解析・研究用グラフ出力ワークベンチ")
    parser.add_argument("--dev", action="store_true", help="Connect to Vite dev server at localhost:5173")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    bridge = WorkbenchBridge(project_root=root)

    if args.dev:
        url = "http://localhost:5173"
    else:
        dist_index = root / "frontend" / "dist" / "index.html"
        if not dist_index.exists():
            raise FileNotFoundError(
                f"Built frontend not found at {dist_index}. "
                "Run 'npm run build' in frontend/ or launch with --dev."
            )
        url = dist_index.as_uri()

    window = webview.create_window(
        title="骨格物理量解析ワークベンチ",
        url=url,
        js_api=bridge,
        width=1460,
        height=920,
        min_size=(1120, 720),
        background_color="#FFFFFF",
    )
    bridge.set_window(window)
    webview.start(bridge.bind_dom_events, window, debug=args.dev)


def _notify_startup_error(root: Path, exc: BaseException) -> None:
    import traceback

    log_dir = root / "outputs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "launch_error.log"
    log_path.write_text(traceback.format_exc(), encoding="utf-8")

    try:
        import ctypes

        msg = (
            f"アプリの起動に失敗しました。\n\n"
            f"詳細: {exc}\n\n"
            f"ログ保存先:\n{log_path}"
        )
        ctypes.windll.user32.MessageBoxW(0, msg, "骨格物理量解析ワークベンチ - 起動エラー", 0x10)
    except Exception:
        pass


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        _notify_startup_error(Path(__file__).resolve().parent, exc)
        raise
