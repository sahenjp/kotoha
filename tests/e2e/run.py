"""End-to-end check in a private headless session.

Starts its own compositor, D-Bus, Fcitx5 and text field, then types on a
virtual keyboard. Nothing here touches the running desktop.

usage: run.py WORKDIR [labwc|hyprland]
"""
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = Path(sys.argv[1]).resolve()
WM = sys.argv[2] if len(sys.argv) > 2 else "labwc"
procs = []


def spawn(cmd, env, log):
    p = subprocess.Popen(cmd, env=env, stdout=open(WORK / log, "w"), stderr=subprocess.STDOUT, start_new_session=True)
    procs.append(p)
    return p


def wait(what, test, limit=10.0):
    end = time.time() + limit
    while time.time() < end:
        if test():
            return
        time.sleep(0.02)
    raise SystemExit(f"timeout: {what}")


def environment():
    shutil.rmtree(WORK, ignore_errors=True)
    home, run = WORK / "h", WORK / "r"
    for d in (home / ".config/fcitx5", home / ".local/share/fcitx5/addon", home / ".local/share/fcitx5/inputmethod", run):
        d.mkdir(parents=True)
    run.chmod(0o700)
    data = home / ".local/share/fcitx5"
    shutil.copy(ROOT / "fcitx/addon.conf", data / "addon/kotoha.conf")
    shutil.copy(ROOT / "fcitx/inputmethod.conf", data / "inputmethod/kotoha.conf")
    (home / ".config/fcitx5/profile").write_text(
        "[Groups/0]\nName=Default\nDefault Layout=us\nDefaultIM=kotoha\n"
        "[Groups/0/Items/0]\nName=kotoha\nLayout=\n[GroupOrder]\n0=Default\n"
    )
    # Inherit almost nothing, so no display or bus of the real session leaks in.
    env = {k: os.environ[k] for k in ("PATH", "LANG", "USER") if k in os.environ}
    env |= {
        "HOME": str(home),
        "XDG_RUNTIME_DIR": str(run),
        "XDG_CONFIG_HOME": str(home / ".config"),
        "XDG_DATA_HOME": str(home / ".local/share"),
        "FCITX_ADDON_DIRS": f"{ROOT}/target/addon:/usr/lib/fcitx5",
        "KOTOHA_DICT": str(ROOT / "target/kotoha.dict"),
        "KOTOHA_PROGRAM": str(ROOT / "target/release/kotoha"),
        "WLR_BACKENDS": "headless",
        "WLR_RENDERER": "pixman",
        "WLR_LIBINPUT_NO_DEVICES": "1",
        "GSK_RENDERER": "cairo",
        "NO_AT_BRIDGE": "1",
    }
    if m := os.environ.get("KOTOHA_MODEL"):
        env["KOTOHA_MODEL"] = m
    return env, run


def start():
    env, run = environment()
    bus = subprocess.run(
        ["dbus-daemon", "--session", "--fork", "--print-address=1", "--print-pid=1"],
        env=env, capture_output=True, text=True, check=True,
    ).stdout.split()
    env["DBUS_SESSION_BUS_ADDRESS"] = bus[0]
    if WM == "hyprland":
        conf = WORK / "hyprland.conf"
        conf.write_text(
            "monitor=,1280x800@60,0x0,1\nanimations { enabled = false }\nmisc { disable_hyprland_logo = true }\n"
            "ecosystem { no_update_news = true\n no_donation_nag = true }\n"
        )
        # Hyprland has no headless switch, so it runs nested in a headless labwc.
        spawn(["labwc"], env | {"WLR_RENDERER": "gles2"}, "outer.log")
        wait("outer compositor", lambda: (run / "wayland-0").is_socket())
        nested = env | {"WAYLAND_DISPLAY": "wayland-0", "HYPRLAND_NO_SD_VARS": "1", "HYPRLAND_NO_SD_NOTIFY": "1"}
        spawn(["Hyprland", "--config", str(conf)], nested, "wm.log")
    else:
        # The startup command reveals which X display belongs to this compositor.
        spawn(["labwc", "-s", f"sh -c 'echo $DISPLAY > {WORK}/x11'"], env, "wm.log")
    inner = "wayland-1" if WM == "hyprland" else "wayland-0"
    wait("compositor", lambda: (run / inner).is_socket())
    env["WAYLAND_DISPLAY"] = inner
    time.sleep(0.4)
    if (WORK / "x11").exists() and (x := (WORK / "x11").read_text().strip()):
        env["DISPLAY"] = x
    spawn(["fcitx5", "--verbose", "default=4"], env | ({"WAYLAND_DEBUG": "client"} if os.environ.get("TRACE") else {}), "fcitx.log")
    time.sleep(1.2)
    spawn([sys.executable, str(ROOT / "tests/e2e/app.py"), str(WORK / "field.json")], env | {"GDK_BACKEND": "wayland"}, "app.log")
    wait("text field", (WORK / "field.json").exists)
    time.sleep(0.8)
    kbd = subprocess.Popen([str(ROOT / "target/addon/vkbd")], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    procs.append(kbd)
    return env, kbd, int(bus[1])


def xim(env, do, shot, check):
    """Types into an X11 client; needs the compositor's Xwayland."""
    if "DISPLAY" not in env:
        print("skip X11 (no Xwayland)")
        return
    env = env | {"XMODIFIERS": "@im=fcitx"}
    out = WORK / "xim.log"
    spawn([str(ROOT / "target/addon/xim")], env, "xim.log")
    wait("X11 client", lambda: "ready" in out.read_text())
    time.sleep(1.2)
    do("t kikann", "k space", "w 250")
    shot("5-x11")
    do("k enter", "w 100")
    check("X11 commit", out.read_text().split("ready\n")[-1].strip(), lambda t: len(t) == 2)


def main():
    env, kbd, bus = start()
    failed = []

    def field():
        for _ in range(50):
            try:
                return json.loads((WORK / "field.json").read_text())
            except ValueError:
                time.sleep(0.01)

    def do(*commands):
        for c in commands:
            kbd.stdin.write(c + "\n")
            kbd.stdin.flush()
            assert kbd.stdout.readline() == "ok\n", "keyboard died"
        # Wait until the application has settled.
        last, end = None, time.time() + 2
        while time.time() < end:
            time.sleep(0.12)
            now = field()
            if now == last:
                break
            last = now
        return now

    def shot(name):
        subprocess.run(["grim", str(WORK / f"{name}.png")], env=env, check=False)

    def check(name, got, want):
        ok = want(got) if callable(want) else got == want
        print(("ok   " if ok else "FAIL ") + name + ("" if ok else f": {got!r}"))
        if not ok:
            failed.append(name)

    try:
        s = do("t kyouhaiitenkidesune")
        check("live conversion is inline", s, {"text": "", "preedit": "今日はいい天気ですね"})
        shot("1-live")
        s = do("k enter")
        check("enter commits", s, {"text": "今日はいい天気ですね", "preedit": ""})

        s = do("k C-bs", "w 150")
        check("undo", s, {"text": "", "preedit": "今日はいい天気ですね"})
        do("k esc")

        do("t kikan", "k space", "w 250")
        shot("2-window")
        s = do("k space")
        second = s["preedit"]
        s = do("k enter")
        check("second candidate commits", (s["text"], s["preedit"]), (second, ""))

        base = s["text"]
        s = do("t kikann", "w 150")
        check("the choice is remembered", s["preedit"], second)
        s = do("k esc")
        check("escape clears", s, {"text": base, "preedit": ""})

        s = do("t otukaresamadesu", "k enter", "t otukaresamadesu", "k enter", "t otuka", "w 100")
        shot("3-hint")
        s = do("k tab", "k enter")
        check("tab completes", s["text"], lambda t: t.endswith("お疲れ様です" * 3) or t.count("様です") == 3)

        before = s["text"]
        s = do("k space", "k enter", "k bs", "k bs")
        check("plain keys reach the app", s["text"], before)

        t = time.time()
        s = do("r 8 korehahayakuutteminihonngowotadashikuhenkandekirukanotesutodesu", "k enter")
        print(f"     fast typing took {time.time() - t:.2f}s")
        check("fast typing", s["text"][len(before):], lambda t: t.endswith("テストです") and "日本語を正しく変換できるか" in t)
        before = s["text"]
        s = do("r 1 kyouhagakkouniikimashita", "k enter", "k enter")
        check("double enter keeps the commit", s["text"], before + "今日は学校に行きました\n")
        do("k enter", "t kisyanokisyahakisyadekisyasita", "w 300")
        do("k space", "w 200", "k right", "w 200")
        shot("4-phrases")
        do("k esc", "k esc")

        fcitx = next(p for p in procs if p.args[0] == "fcitx5")
        check("fcitx survived", fcitx.poll(), None)
        if env.get("KOTOHA_MODEL"):
            out = subprocess.run(["pgrep", "-s", str(fcitx.pid), "-f", "kotoha brain"], capture_output=True, text=True).stdout
            check("model process runs", bool(out.strip()), True)
            for pid in out.split():
                os.kill(int(pid), signal.SIGKILL)
            time.sleep(0.2)
            s = do("k enter", "t tesuto", "k enter")
            check("typing survives a model crash", s["text"], lambda t: t.endswith("テスト"))
            check("fcitx survived the crash", fcitx.poll(), None)
            alive = lambda: subprocess.run(["pgrep", "-s", str(fcitx.pid), "-f", "kotoha brain"], capture_output=True).returncode == 0
            check("the model comes back", alive(), True)
        xim(env, do, shot, check)
    finally:
        for p in reversed(procs):
            try:
                os.killpg(p.pid, signal.SIGTERM) if p.args[0] not in (str(ROOT / "target/addon/vkbd"),) else p.kill()
            except ProcessLookupError:
                pass
        os.kill(bus, signal.SIGTERM)
    print("failed: " + ", ".join(failed) if failed else "all passed")
    return bool(failed)


sys.exit(main())
