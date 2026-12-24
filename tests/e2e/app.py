"""Plain GTK text field that mirrors its committed text and preedit to a file."""
import json
import sys

import gi

gi.require_version("Gtk", "4.0")
from gi.repository import Gtk  # noqa: E402

out = sys.argv[1]
state = {"text": "", "preedit": ""}


def save():
    with open(out, "w") as f:
        json.dump(state, f, ensure_ascii=False)


def start(app):
    win = Gtk.ApplicationWindow(application=app, title="field", default_width=900, default_height=640)
    view = Gtk.TextView(left_margin=40, top_margin=60, wrap_mode=Gtk.WrapMode.CHAR)
    css = Gtk.CssProvider()
    css.load_from_string("textview, textview text { font: 22px 'Noto Sans CJK JP'; background: #f4f5f7; color: #1b2430; }")
    Gtk.StyleContext.add_provider_for_display(win.get_display(), css, 800)
    buf = view.get_buffer()

    def changed(*_):
        state["text"] = buf.get_text(*buf.get_bounds(), False)
        save()

    def preedit(_, text):
        state["preedit"] = text
        save()

    buf.connect("changed", changed)
    view.connect("preedit-changed", preedit)
    win.set_child(view)
    win.present()
    view.grab_focus()
    save()


app = Gtk.Application(application_id="org.kotoha.field")
app.connect("activate", start)
app.run()
