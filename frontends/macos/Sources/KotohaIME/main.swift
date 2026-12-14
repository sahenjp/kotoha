import Carbon
import Cocoa
import InputMethodKit
import CKotoha

private func takeString(_ pointer: UnsafeMutablePointer<CChar>?) -> String? {
    guard let pointer = pointer else { return nil }
    defer { kotoha_string_free(pointer) }
    return String(validatingUTF8: pointer)
}

private func takeView(_ pointer: UnsafeMutablePointer<CChar>?) -> [String: Any]? {
    guard let text = takeString(pointer),
          let object = try? JSONSerialization.jsonObject(with: Data(text.utf8)) else { return nil }
    return object as? [String: Any]
}

private final class Engine {
    static let shared = Engine()
    let handle: OpaquePointer?

    private init() {
        let configured = takeString(kotoha_default_dict_path())
        let bundled = Bundle.main.path(forResource: "mozc", ofType: "kdict")
        let path = [configured, bundled].compactMap { $0 }.first { FileManager.default.fileExists(atPath: $0) }
        var error: UnsafeMutablePointer<CChar>?
        handle = path.flatMap { kotoha_engine_new($0, &error) }
        if let message = takeString(error) { NSLog("Kotoha: %@", message) }
        if path == nil { NSLog("Kotoha: install mozc.kdict in ~/Library/Application Support/kotoha") }
    }

    deinit { kotoha_engine_free(handle) }
}

class KotohaInputController: IMKInputController {
    private let session = Engine.shared.handle.flatMap { kotoha_session_new($0) }
    private var panel: IMKCandidates?
    private var choices: [String] = []
    private var selecting = false
    private var commitOnPick = true
    private let replacement = NSRange(location: NSNotFound, length: 0)

    override init!(server: IMKServer!, delegate: Any!, client inputClient: Any!) {
        super.init(server: server, delegate: delegate, client: inputClient)
        panel = IMKCandidates(server: server, panelType: IMKCandidatePanelType(kIMKSingleColumnScrollingCandidatePanel))
    }

    deinit { kotoha_session_free(session) }

    override func candidates(_ sender: Any!) -> [Any]! { choices }

    override func candidateSelected(_ candidateString: NSAttributedString!) {
        guard let value = candidateString?.string, let index = choices.firstIndex(of: value),
              let client = client() else { return }
        _ = pick(index, client)
    }

    private func pick(_ index: Int, _ client: IMKTextInput) -> Bool {
        guard choices.indices.contains(index),
              update(kotoha_session_select_candidate(session, index), client) else { return false }
        if commitOnPick { commitComposition(client) }
        return true
    }

    private func hideCandidates() {
        selecting = false
        choices = []
        panel?.hide()
    }

    private func update(_ response: UnsafeMutablePointer<CChar>?, _ client: IMKTextInput) -> Bool {
        guard let view = takeView(response) else { return false }
        guard view["passthrough"] as? Bool != true else { hideCandidates(); return false }
        let text = view["display_text"] as? String ?? ""
        let cursor = max(0, view["cursor_char"] as? Int ?? text.unicodeScalars.count)
        let caret = String(text.unicodeScalars.prefix(cursor)).utf16.count
        client.setMarkedText(text, selectionRange: NSRange(location: caret, length: 0),
                             replacementRange: replacement)
        let prefs = view["runtime_prefs"] as? [String: Any]
        commitOnPick = prefs?["auto_commit_on_candidate_pick"] as? Bool ?? true
        selecting = view["mode"] as? String == "Selecting"
        choices = view["candidates"] as? [String] ?? []
        if selecting && !choices.isEmpty {
            panel?.update()
            panel?.show(IMKCandidatesLocationHint(kIMKLocateCandidatesBelowHint))
            if let index = view["candidate_index"] as? Int, choices.indices.contains(index), let panel = panel {
                _ = panel.selectCandidate(withIdentifier: panel.candidateIdentifier(atLineNumber: index))
            }
        } else {
            panel?.hide()
        }
        return true
    }

    override func commitComposition(_ sender: Any!) {
        guard let session = session, kotoha_session_is_composing(session),
              let client = sender as? IMKTextInput else { return }
        if let text = takeView(kotoha_session_commit(session))?["text"] as? String {
            client.insertText(text, replacementRange: replacement)
        }
        hideCandidates()
    }

    override func deactivateServer(_ sender: Any!) {
        commitComposition(sender)
        _ = takeString(kotoha_session_reset(session))
        hideCandidates()
        super.deactivateServer(sender)
    }

    override func handle(_ event: NSEvent!, client sender: Any!) -> Bool {
        guard let event = event, event.type == .keyDown, let session = session,
              let client = sender as? IMKTextInput else { return false }
        let secure = IsSecureEventInputEnabled()
        kotoha_session_set_context(session, client.bundleIdentifier() ?? "", nil, secure)
        if secure { hideCandidates(); return false }
        if !event.modifierFlags.intersection([.command, .control, .option]).isEmpty { return false }
        let composing = kotoha_session_is_composing(session)
        let shift = event.modifierFlags.contains(.shift)
        switch event.keyCode {
        case 36, 76: // Return, keypad Enter
            guard composing else { return false }
            commitComposition(client)
            return true
        case 49 where selecting && shift:
            return update(kotoha_session_prev_candidate(session), client)
        case 49 where composing:
            return update(kotoha_session_convert_fast(session), client)
        case 48 where composing:
            return update(kotoha_session_tab_complete(session), client)
        case 53 where composing:
            return update(kotoha_session_escape(session), client)
        case 51 where composing:
            return update(kotoha_session_backspace(session), client)
        case 123, 124:
            guard composing else { return false }
            let delta: Int32 = event.keyCode == 123 ? -1 : 1
            if selecting {
                if shift { return update(kotoha_session_resize_segment(session, delta), client) }
                return update(delta < 0 ? kotoha_session_prev_segment(session)
                                        : kotoha_session_next_segment(session), client)
            }
            return update(kotoha_session_move_cursor(session, delta), client)
        case 125, 126:
            guard selecting else { return false }
            return update(event.keyCode == 125 ? kotoha_session_next_candidate(session)
                                               : kotoha_session_prev_candidate(session), client)
        default:
            let scriptKeys: [UInt16] = [97, 98, 100, 101, 109] // F6 ... F10
            if composing, let kind = scriptKeys.firstIndex(of: event.keyCode) {
                return update(kotoha_session_convert_script(session, UInt8(kind)), client)
            }
            guard let bytes = event.characters?.utf8, bytes.count == 1,
                  let ascii = bytes.first, (33...126).contains(ascii) else { return false }
            if selecting && (49...57).contains(ascii) { return pick(Int(ascii - 49), client) }
            if selecting { commitComposition(client) }
            return update(kotoha_session_key_ascii(session, ascii), client)
        }
    }
}

if CommandLine.arguments.dropFirst().first == "--register" {
    let status = TISRegisterInputSource(Bundle.main.bundleURL as CFURL)
    if status != noErr { NSLog("TISRegisterInputSource returned %d", status) }
    exit(status == noErr ? 0 : 1)
}

let app = NSApplication.shared
let server = IMKServer(name: "Kotoha_Connection", bundleIdentifier: Bundle.main.bundleIdentifier!)
withExtendedLifetime(server) { app.run() }
