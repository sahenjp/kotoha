// Adapter between Fcitx5, whose addon ABI is C++ only, and the Kotoha engine.
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>

#include <fcitx-config/configuration.h>
#include <fcitx-config/enum.h>
#include <fcitx-config/iniparser.h>
#include <fcitx-utils/dbus/bus.h>
#include <fcitx-utils/dbus/variant.h>
#include <fcitx-utils/event.h>
#include <fcitx-utils/i18n.h>
#include <fcitx-utils/log.h>
#include <fcitx-utils/utf8.h>
#include <fcitx/addonfactory.h>
#include <fcitx/addonmanager.h>
#include <fcitx/candidatelist.h>
#include <fcitx/inputcontext.h>
#include <fcitx/inputcontextmanager.h>
#include <fcitx/inputcontextproperty.h>
#include <fcitx/inputmethodengine.h>
#include <fcitx/inputpanel.h>
#include <fcitx/instance.h>
#include <fcitx/surroundingtext.h>
#include <fcitx/userinterface.h>
#include <fcitx-module/dbus/dbus_public.h>
#include <fcitx-module/wayland/wayland_public.h>
#include <fcitx-module/xcb/xcb_public.h>

#include "kotoha.h"
#include "panel.h"
#include "third_party/waylandim_public.h"
#include "third_party/zwp_input_method_v2.h"

using namespace fcitx;

FCITX_CONFIG_ENUM(PanelTheme, Auto, Light, Dark);

struct PanelThemeLabels : EnumAnnotation {
    void dumpDescription(RawConfig &config) const {
        EnumAnnotation::dumpDescription(config);
        config.setValueByPath("EnumI18n/0", "システムに合わせる");
        config.setValueByPath("EnumI18n/1", "ライト");
        config.setValueByPath("EnumI18n/2", "ダーク");
    }
};

FCITX_CONFIGURATION(
    KotohaConfig, Option<bool> live{this, "Live", "入力しながら自動で変換する（ライブ変換）", true};
    Option<bool> neural{this, "Neural", "ローカルAIで変換精度を上げる", true};
    Option<bool> gpu{this, "Gpu", "AIの計算にGPUを使う（再起動後に反映）", true};
    Option<bool> learn{this, "Learn", "選び直した変換を覚える", true};
    Option<bool> predict{this, "Predict", "よく使う文の続きをTabで補完する", true};
    Option<bool> wideSpace{this, "WideSpace", "スペースキーで全角スペースを入力する", false};
    OptionWithAnnotation<PanelTheme, PanelThemeLabels> theme{this, "Theme", "候補ウィンドウの配色",
                                                                     PanelTheme::Auto};
    Option<bool> motion{this, "Motion", "候補ウィンドウを動かす", true};
    Option<int, IntConstrain> size{this, "FontSize", "候補の文字サイズ（px）", 14, IntConstrain(10, 32)};
    Option<std::string> font{this, "Font", "候補のフォント", "Noto Sans CJK JP"};
    Option<int, IntConstrain> page{this, "PageSize", "1ページの候補数", 9, IntConstrain(3, 9)};);

namespace {

constexpr char ConfigFile[] = "conf/kotoha.conf";

std::string env(const char *name) {
    const char *v = std::getenv(name);
    return v ? v : "";
}

std::string userData() {
    auto base = env("XDG_DATA_HOME");
    return (base.empty() ? env("HOME") + "/.local/share" : base) + "/kotoha";
}

// The user's own copy wins over the packaged file.
std::string locate(const char *variable, std::initializer_list<const char *> names) {
    if (auto v = env(variable); !v.empty()) {
        return v;
    }
    std::error_code ec;
    for (const auto &dir : {userData(), std::string(KOTOHA_DATA)}) {
        for (const auto *name : names) {
            if (std::filesystem::exists(dir + "/" + name, ec)) {
                return dir + "/" + name;
            }
        }
    }
    return {};
}

struct EngineDeleter {
    void operator()(KtEngine *e) const { kt_engine_free(e); }
};

class Kotoha;

class State final : public InputContextProperty {
public:
    explicit State(Kotoha *owner) : owner_(owner) {}
    ~State() override;
    KtSession *session = kt_session_new();

private:
    Kotoha *owner_;
};

class Word final : public CandidateWord {
public:
    Word(Kotoha *owner, const KtCand &c, int row) : CandidateWord(Text(c.text)), owner_(owner), row_(row) {
        setComment(Text(c.note));
    }
    void select(InputContext *ic) const override;

private:
    Kotoha *owner_;
    int row_;
};

class Kotoha final : public InputMethodEngineV2 {
public:
    explicit Kotoha(Instance *instance) : instance_(instance), factory_([this](InputContext &) { return new State(this); }) {
        readAsIni(config_, ConfigFile);
        openEngine();
        instance_->inputContextManager().registerProperty("kotohaState", &factory_);
        watchDisplays();
        watchColorScheme();
    }

    ~Kotoha() override {
        // Sessions go first: they still reach the windows below.
        factory_.unregister();
        for (auto &[name, p] : wayland_) {
            panel_wayland_free(p.panel);
        }
        for (auto &[name, p] : x11_) {
            panel_x11_free(p.panel);
        }
    }

    const Configuration *getConfig() const override { return &config_; }

    void setConfig(const RawConfig &raw) override {
        config_.load(raw, true);
        safeSaveAsIni(config_, ConfigFile);
        applyConfig();
    }

    void reloadConfig() override {
        readAsIni(config_, ConfigFile);
        applyConfig();
    }

    void activate(const InputMethodEntry &, InputContextEvent &event) override {
        auto *ic = event.inputContext();
        focused_ = ic->watch();
        kt_session_context(session(ic), nullptr);
    }

    void deactivate(const InputMethodEntry &, InputContextEvent &event) override {
        auto *ic = event.inputContext();
        auto *s = session(ic);
        if (kt_session_active(s)) {
            kt_session_flush(engine_.get(), s);
            // On focus loss Fcitx itself commits the preedit it holds.
            if (event.type() != EventType::InputContextFocusOut) {
                ic->commitString(kt_session_view(engine_.get(), s)->commit);
            }
        }
        clear(ic);
    }

    void reset(const InputMethodEntry &, InputContextEvent &event) override {
        kt_session_reset(session(event.inputContext()));
        clear(event.inputContext());
    }

    void keyEvent(const InputMethodEntry &, KeyEvent &event) override {
        if (!engine_ || event.isRelease() || event.rawKey().isModifier()) {
            return;
        }
        auto *ic = event.inputContext();
        auto *s = session(ic);
        const auto caps = ic->capabilityFlags();
        if (caps.test(CapabilityFlag::Password)) {
            return;
        }
        focused_ = ic->watch();
        // Deliver a held commit first; this key may belong to the application.
        if (kt_session_release(engine_.get(), s)) {
            show(ic);
        }
        if (!kt_session_active(s)) {
            kt_session_private(s, caps.test(CapabilityFlag::Sensitive));
            if (auto before = textBefore(ic)) {
                kt_session_context(s, before->c_str());
            }
        }
        const auto key = event.rawKey();
        if (kt_session_key(engine_.get(), s, key.sym(), key.states().toInteger())) {
            event.filterAndAccept();
            show(ic);
        }
        timer_.reset();
        if (const int wait = kt_session_wait(s); wait > 0) {
            const auto due = now(CLOCK_MONOTONIC) + static_cast<uint64_t>(wait) * 1000;
            timer_ = instance_->eventLoop().addTimeEvent(CLOCK_MONOTONIC, due, 1000, [this](EventSourceTime *, uint64_t) {
                if (auto *held = focused_.get(); held && kt_session_tick(engine_.get(), session(held))) {
                    show(held);
                }
                return true;
            });
        }
    }

    void pick(InputContext *ic, int row) {
        kt_session_pick(engine_.get(), session(ic), row);
        show(ic);
    }

    // Windows keep pointers into a session's view and the configured style.
    void hidePanels() {
        for (auto &[name, p] : wayland_) {
            if (p.panel) {
                panel_wayland_hide(p.panel);
            }
        }
        for (auto &[name, p] : x11_) {
            if (p.panel) {
                panel_x11_hide(p.panel);
            }
        }
    }

private:
    struct WaylandPanel {
        wl_display *display = nullptr;
        PanelWayland *panel = nullptr;
    };
    struct X11Panel {
        xcb_connection_t *conn = nullptr;
        int screen = 0;
        PanelX11 *panel = nullptr;
    };

    KtSession *session(InputContext *ic) { return ic->propertyFor(&factory_)->session; }

    void openEngine() {
        const auto dict = locate("KOTOHA_DICT", {"kotoha.dict"});
        const auto model =
            locate("KOTOHA_MODEL", {"kotoha-ultra-90m-v1-Q8_0.gguf", "kotoha-ultra-90m-v1-Q4_K_M.gguf"});
        auto program = env("KOTOHA_PROGRAM");
        if (program.empty()) {
            program = KOTOHA_LIBEXEC "/kotoha";
        }
        std::error_code ec;
        std::filesystem::create_directories(userData(), ec);
        const auto memory = userData() + "/memory.tsv";
        engine_.reset(kt_engine_new(dict.c_str(), memory.c_str(), program.c_str(),
                                    model.empty() || !*config_.neural ? nullptr : model.c_str(), *config_.gpu));
        if (!engine_) {
            FCITX_ERROR() << "Kotoha: cannot open the dictionary " << dict;
            return;
        }
        applyConfig();
        const int fd = kt_engine_event(engine_.get());
        if (fd >= 0) {
            reply_ = instance_->eventLoop().addIOEvent(fd, IOEventFlag::In, [this](EventSourceIO *, int, IOEventFlags) {
                kt_engine_drain(engine_.get());
                if (auto *ic = focused_.get(); ic && kt_session_poll(engine_.get(), session(ic))) {
                    show(ic);
                }
                return true;
            });
        }
    }

    void applyConfig() {
        const KtConfig c{*config_.live,  *config_.predict,   *config_.learn,
                         *config_.neural, *config_.wideSpace, *config_.page};
        kt_engine_config(engine_.get(), &c);
        hidePanels();
    }

    // Nothing unless the application reports the text around the cursor.
    static std::optional<std::string> textBefore(InputContext *ic) {
        const auto &t = ic->surroundingText();
        if (!ic->capabilityFlags().test(CapabilityFlag::SurroundingText) || !t.isValid()) {
            return std::nullopt;
        }
        const auto &text = t.text();
        const auto n = utf8::lengthValidated(text);
        if (n == utf8::INVALID_LENGTH || t.cursor() > n) {
            return std::nullopt;
        }
        return text.substr(0, utf8::ncharByteLength(text.begin(), t.cursor()));
    }

    void show(InputContext *ic) {
        const KtView *v = kt_session_view(engine_.get(), session(ic));
        if (v->delete_before > 0) {
            ic->deleteSurroundingText(-v->delete_before, v->delete_before);
        }
        if (*v->commit) {
            ic->commitString(v->commit);
        }
        Text preedit;
        for (int i = 0; i < v->n_spans; i++) {
            TextFormatFlags f = TextFormatFlag::Underline;
            // A highlight makes Fcitx report a range, and browsers then place the
            // window at its end. A plain cursor keeps it at the phrase start.
            if (v->spans[i].style == KT_FOCUS && std::string_view(ic->frontendName()) != "wayland_v2") {
                f |= TextFormatFlag::HighLight;
            }
            preedit.append(v->spans[i].text, f);
        }
        preedit.setCursor(v->caret);
        auto &panel = ic->inputPanel();
        panel.reset();
        const bool inline_ = ic->capabilityFlags().test(CapabilityFlag::Preedit);
        if (inline_) {
            panel.setClientPreedit(preedit);
        }
        ic->updatePreedit();
        if (!showOwn(ic, v, !inline_)) {
            if (!inline_) {
                panel.setPreedit(preedit);
            }
            showStock(ic, v);
        }
        ic->updateUserInterface(UserInterfaceComponent::InputPanel);
    }

    PanelStyle style(bool compose) const {
        const bool dark = *config_.theme == PanelTheme::Dark || (*config_.theme == PanelTheme::Auto && dark_);
        return {dark, static_cast<double>(*config_.size), config_.font->c_str(), compose, *config_.motion};
    }

    bool showOwn(InputContext *ic, const KtView *v, bool compose) {
        if (ic->capabilityFlags().test(CapabilityFlag::ClientSideInputPanel)) {
            return false;
        }
        const auto look = style(compose);
        const auto display = ic->display();
        if (std::string_view(ic->frontendName()) == "wayland_v2") {
            auto it = wayland_.find(display.substr(display.find(':') + 1));
            auto *addon = instance_->addonManager().addon("waylandim", true);
            if (it == wayland_.end() || !addon) {
                return false;
            }
            auto &p = it->second;
            if (!panel_wanted(v, &look)) {
                if (p.panel) {
                    panel_wayland_hide(p.panel);
                }
                return true;
            }
            if (!p.panel) {
                p.panel = panel_wayland_new(p.display, onClick, this);
            }
            auto *im = wayland::rawPointer(addon->call<IWaylandIMModule::getInputMethodV2>(ic));
            return p.panel && im && panel_wayland_show(p.panel, im, v, &look);
        }
        if (display.starts_with("x11:")) {
            auto it = x11_.find(display.substr(4));
            if (it == x11_.end()) {
                return false;
            }
            auto &p = it->second;
            if (!p.panel) {
                p.panel = panel_x11_new(p.conn, p.screen);
            }
            if (!p.panel) {
                return false;
            }
            if (!panel_wanted(v, &look)) {
                panel_x11_hide(p.panel);
                return true;
            }
            const auto r = ic->cursorRect();
            return panel_x11_show(p.panel, r.left(), r.top(), r.height(), ic->scaleFactor(), v, &look);
        }
        return false;
    }

    void showStock(InputContext *ic, const KtView *v) {
        auto &panel = ic->inputPanel();
        if (v->n_cands > 0) {
            auto list = std::make_unique<CommonCandidateList>();
            list->setPageSize(v->n_cands);
            list->setLayoutHint(CandidateLayoutHint::Vertical);
            for (int i = 0; i < v->n_cands; i++) {
                list->append<Word>(this, v->cands[i], i);
            }
            list->setGlobalCursorIndex(v->pick);
            panel.setCandidateList(std::move(list));
            panel.setAuxDown(Text(std::to_string(v->offset + v->pick + 1) + " / " + std::to_string(v->total)));
        } else if (*v->hint) {
            panel.setAuxDown(Text(std::string("Tab  ") + v->hint));
        }
    }

    void clear(InputContext *ic) {
        hidePanels();
        ic->inputPanel().reset();
        ic->updatePreedit();
        ic->updateUserInterface(UserInterfaceComponent::InputPanel);
    }

    static void onClick(void *data, int row) {
        auto *self = static_cast<Kotoha *>(data);
        if (auto *ic = self->focused_.get()) {
            self->pick(ic, row);
        }
    }

    void watchDisplays() {
        auto &addons = instance_->addonManager();
        if (auto *w = addons.addon("wayland", true)) {
            hooks_.emplace_back(w->call<IWaylandModule::addConnectionCreatedCallback>(
                [this](const std::string &name, wl_display *display, FocusGroup *) { wayland_[name].display = display; }));
            hooks_.emplace_back(
                w->call<IWaylandModule::addConnectionClosedCallback>([this](const std::string &name, wl_display *) {
                    if (auto it = wayland_.find(name); it != wayland_.end()) {
                        panel_wayland_free(it->second.panel);
                        wayland_.erase(it);
                    }
                }));
        }
        if (auto *x = addons.addon("xcb", true)) {
            hooks_.emplace_back(x->call<IXCBModule::addConnectionCreatedCallback>(
                [this](const std::string &name, xcb_connection_t *conn, int screen, FocusGroup *) {
                    x11_[name] = {conn, screen, nullptr};
                }));
            hooks_.emplace_back(
                x->call<IXCBModule::addConnectionClosedCallback>([this](const std::string &name, xcb_connection_t *) {
                    if (auto it = x11_.find(name); it != x11_.end()) {
                        panel_x11_free(it->second.panel);
                        x11_.erase(it);
                    }
                }));
        }
    }

    // Follows the desktop's light or dark preference through the portal.
    void watchColorScheme() {
        auto *addon = instance_->addonManager().addon("dbus", true);
        auto *bus = addon ? addon->call<IDBusModule::bus>() : nullptr;
        if (!bus) {
            return;
        }
        static constexpr char service[] = "org.freedesktop.portal.Desktop", path[] = "/org/freedesktop/portal/desktop",
                       iface[] = "org.freedesktop.portal.Settings", space[] = "org.freedesktop.appearance";
        auto apply = [this](const dbus::Variant &v) {
            if (v.signature() == "u") {
                dark_ = v.dataAs<uint32_t>() == 1;
            }
        };
        scheme_ = bus->addMatch(dbus::MatchRule(service, path, iface, "SettingChanged"), [apply](dbus::Message &m) {
            std::string ns, key;
            dbus::Variant v;
            if (m >> ns >> key && ns == space && key == "color-scheme" && m >> v) {
                apply(v);
            }
            return true;
        });
        auto ask = bus->createMethodCall(service, path, iface, "ReadOne");
        ask << space << "color-scheme";
        query_ = ask.callAsync(0, [apply](dbus::Message &m) {
            dbus::Variant v;
            if (!m.isError() && m >> v) {
                apply(v);
            }
            return true;
        });
    }

    Instance *instance_;
    FactoryFor<State> factory_;
    KotohaConfig config_;
    std::unique_ptr<KtEngine, EngineDeleter> engine_;
    std::unique_ptr<EventSourceIO> reply_;
    std::unique_ptr<EventSourceTime> timer_;
    std::unordered_map<std::string, WaylandPanel> wayland_;
    std::unordered_map<std::string, X11Panel> x11_;
    std::vector<std::unique_ptr<HandlerTableEntryBase>> hooks_;
    std::unique_ptr<dbus::Slot> scheme_, query_;
    TrackableObjectReference<InputContext> focused_;
    bool dark_ = false;
};

State::~State() {
    owner_->hidePanels();
    kt_session_free(session);
}

void Word::select(InputContext *ic) const { owner_->pick(ic, row_); }

class Factory final : public AddonFactory {
    AddonInstance *create(AddonManager *manager) override { return new Kotoha(manager->instance()); }
};

} // namespace

FCITX_ADDON_FACTORY_V2(kotoha, Factory);
