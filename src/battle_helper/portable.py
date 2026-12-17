"""Portable entry point; dispatch the child reader before importing Qt."""
from __future__ import annotations
import os
import sys


def main(argv=None) -> int:
    os.environ["BATTLE_HELPER_STANDALONE"] = "1"
    args = list(sys.argv[1:] if argv is None else argv)
    # Windowed Windows executables have no standard streams.
    for name in ("stdout", "stderr"):
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))
    if args[:1] == ["--reader"]:
        from src.cv_bridge.direct_reader import main as reader_main
        sys.argv = [sys.argv[0], *args[1:]]
        return reader_main()
    from .runtime import LEAN_PROFILE
    profile = LEAN_PROFILE
    from .telemetry import mark
    mark("launch", profile=profile.name)
    if args[:1] == ["--self-check-ui"]:
        return ui_self_check(args[1:])
    if args[:1] == ["--self-check"]:
        try:
            return self_check(args[1:])
        except Exception:
            import json
            import traceback
            from pathlib import Path
            report = {"ok": False, "error": traceback.format_exc()}
            if len(args) > 1:
                Path(args[1]).write_text(json.dumps(report, indent=2), encoding="utf-8")
            else:
                print(json.dumps(report))
            return 1
    from .cli import main as shared_main
    # Open the window immediately. Connection/setup are asynchronous menu actions.
    return shared_main(args or ["--ui"], profile=profile)


def self_check(args) -> int:
    """Offline packaged-resource and simulator check; never attaches or uploads."""
    import json
    from pathlib import Path
    from config.helper_paths import resource_root, observer_binary, review_table
    from .dex import get_dex
    from .engine import ChampionsEngine
    from .version import build_identity
    from .service import BattleHelperService, HelperConfig
    from .observation_adapter import SpecSnapshotSource
    from .spec import load_spec
    import frida
    dex = get_dex()
    for name in ("champions_mdid_review_v1.json", "champions_field_effect_review_v1.json"):
        json.loads(review_table(name).read_text(encoding="utf-8"))
    import hashlib
    from src.cv_bridge.direct_observer_host import EXPECTED_HASH
    assert hashlib.sha256(observer_binary().read_bytes()).hexdigest() == EXPECTED_HASH
    source = SpecSnapshotSource([load_spec(resource_root() / "src/battle_helper/resources/example_board.json")], dex)
    built = source.seek(0)
    with BattleHelperService(config=HelperConfig(include_public_teams=False)) as service:
        result = service.analyze(built.snapshot, own_sets=built.own_sets)
        if not result.outgoing or len(result.speed.profiles) != 4:
            raise RuntimeError("The bundled example did not produce complete damage/speed analysis")
        report = {"ok": True, "build": build_identity(), "frida": frida.__version__,
                  "engine": service.engine.version.engine, "sequence": result.input_sequence,
                  "outgoing_results": len(result.outgoing), "speed_profiles": len(result.speed.profiles),
                  "optional_loaded": [n for n in ("torch", "cv2", "easyocr", "imagehash", "PIL", "scipy", "pywt",
                                                    "src.cv_bridge.action_executor") if n in sys.modules]}
    if report["optional_loaded"]:
        raise RuntimeError("Heavy optional runtimes loaded")
    if len(args) > 1:
        from .direct_ingress import helper_packets_from_journal
        packets = helper_packets_from_journal(args[1], max_packets=3)
        if not packets:
            raise RuntimeError("No usable packets in the supplied journal")
        report["journal_packets_checked"] = len(packets)
        report["optional_loaded"] = [n for n in ("torch", "cv2", "easyocr", "imagehash", "PIL", "scipy", "pywt",
                                                 "src.cv_bridge.action_executor") if n in sys.modules]
        if report["optional_loaded"]:
            raise RuntimeError("Heavy optional runtime loaded during journal replay")
    # Native preview reads are build-bound. The runtime must include both the
    # probe source and reviewed tuples; no screenshot matcher is needed.
    preview_probe = resource_root() / "src/cv_bridge/direct_preview_identity.js"
    if not preview_probe.is_file():
        raise RuntimeError("Native preview probe is missing")
    review = json.loads(review_table("preview_identity_review_v1.json").read_text(encoding="utf-8"))
    if review.get("capture_policy") != "preview_ui_identity_v1" or len(review.get("entries") or ()) < 11:
        raise RuntimeError("Reviewed native preview identities are missing")
    report["native_preview"] = {"reviewed_tuples": len(review["entries"]), "probe": True}
    if args:
        Path(args[0]).write_text(json.dumps(report, indent=2), encoding="utf-8")
    else:
        print(json.dumps(report))
    return 0


def ui_self_check(args) -> int:
    """Exercise the packaged window/example without connecting to a device."""
    from pathlib import Path
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication
    from .ui.controller import HelperController
    from .ui.main_window import CompanionWindow
    from .ui.desktop_services import DesktopServices
    from .ui.theme import apply_theme
    from .runtime import LEAN_PROFILE
    app = QApplication.instance() or QApplication([])
    app.setProperty("battleHelperSettingsApp", LEAN_PROFILE.settings_application)
    apply_theme(app)
    controller = HelperController()
    window = CompanionWindow(controller)
    window.desktop_services = DesktopServices(window, LEAN_PROFILE)
    window.setWindowTitle(LEAN_PROFILE.label)
    window.show()
    controller.load_example()
    timer = QTimer()
    def check():
        if controller.presentation.analysis is not None:
            timer.stop()
            if args:
                window.grab().save(str(Path(args[0])))
            window.close()
            app.exit(0)
    timer.timeout.connect(check)
    timer.start(100)
    QTimer.singleShot(20000, lambda: (window.close(), app.exit(1)))
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
