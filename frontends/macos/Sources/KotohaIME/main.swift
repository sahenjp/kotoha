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

private func isShortPureHiragana(_ text: String) -> Bool {
    var count = 0
    for scalar in text.unicodeScalars {
        if scalar.value < 0x3041 || scalar.value > 0x3096 { return false }
        count += 1
        if count > 3 { return false }
    }
    return count >= 2
}

private func endsWithSentenceTerminal(_ text: String) -> Bool {
    text.hasSuffix("。") || text.hasSuffix("、") || text.hasSuffix("！") || text.hasSuffix("？")
}

private func numericTerminalContinuation(_ display: String) -> Bool {
    guard let last = display.unicodeScalars.last, last == "、" || last == "。" else { return false }
    let prefix = display.unicodeScalars.dropLast()
    return prefix.last.map { $0 >= "0" && $0 <= "9" } ?? false
}

private func sentenceContinuationAscii(_ ascii: UInt8) -> Bool {
    switch ascii {
    case 46, 33, 63, 44, 93, 41, 34, 39: // . ! ? , ] ) " '
        return true
    default:
        return false
    }
}

private func shouldAutoCommitOnPunctuation(_ view: [String: Any], _ ascii: UInt8) -> Bool {
    guard ascii == 44 || ascii == 46 else { return false } // ',' or '.'
    guard view["mode"] as? String == "LiveComposing",
          let pending = view["pending_romaji"] as? String, pending.isEmpty,
          let display = view["display_text"] as? String, !display.isEmpty else { return false }
    if ascii == 46 && display.hasSuffix("。") { return true }
    if ascii == 44 && display.hasSuffix("、") { return true }
    return false
}

private final class Engine {
    static let shared = Engine()
    let handle: OpaquePointer?
    let hasNeural: Bool

    private let neuralQueue = DispatchQueue(label: "site.kotoha.ime.neural", qos: .userInitiated)
    private let jobLock = NSLock()
    private var queuedJob: (request: String, completion: (UInt64, String?) -> Void)?
    private var workerRunning = false

    private init() {
        let configured = takeString(kotoha_default_dict_path())
        let bundled = Bundle.main.path(forResource: "mozc", ofType: "kdict")
        let path = [configured, bundled].compactMap { $0 }.first { FileManager.default.fileExists(atPath: $0) }
        var error: UnsafeMutablePointer<CChar>?
        handle = path.flatMap { kotoha_engine_new($0, &error) }
        if let message = takeString(error) { NSLog("Kotoha: %@", message) }
        if path == nil { NSLog("Kotoha: install mozc.kdict in ~/Library/Application Support/kotoha") }
        hasNeural = handle.map { kotoha_engine_has_neural($0) } ?? false
    }

    deinit { kotoha_engine_free(handle) }

    func submitNeural(request: String, completion: @escaping (UInt64, String?) -> Void) {
        guard hasNeural, handle != nil, !request.isEmpty else { return }
        var shouldSchedule = false
        jobLock.lock()
        queuedJob = (request, completion)
        if !workerRunning {
            workerRunning = true
            shouldSchedule = true
        }
        jobLock.unlock()

        if shouldSchedule {
            neuralQueue.async { [weak self] in
                self?.drainNeuralJobs()
            }
        }
    }

    private func drainNeuralJobs() {
        while true {
            jobLock.lock()
            let next = queuedJob
            queuedJob = nil
            if next == nil {
                workerRunning = false
                jobLock.unlock()
                return
            }
            jobLock.unlock()

            guard let job = next, let handle = handle else { continue }
            guard let response = takeView(kotoha_engine_infer_neural(handle, job.request)),
                  let revision = (response["revision"] as? NSNumber)?.uint64Value else {
                if let req = try? JSONSerialization.jsonObject(with: Data(job.request.utf8)) as? [String: Any],
                   let rev = (req["revision"] as? NSNumber)?.uint64Value {
                    job.completion(rev, nil)
                }
                continue
            }
            let surface = response["surface"] as? String
            job.completion(revision, surface?.isEmpty == false ? surface : nil)
        }
    }
}

class KotohaInputController: IMKInputController {
    private static let japaneseModeID = "site.kotoha.inputmethod.Kotoha.Japanese"
    private static let romanModeID = "site.kotoha.inputmethod.Kotoha.Roman"
    private static let jisYenKeyCode: UInt16 = 93
    private static let jisEisuKeyCode: UInt16 = 102
    private static let jisKanaKeyCode: UInt16 = 104
    private static let sharedLock = NSLock()
    private static var sharedDirectMode = false

    private let session = Engine.shared.handle.flatMap { kotoha_session_new($0) }
    private var panel: IMKCandidates?
    private var choices: [String] = []
    private var displayedChoices: [String] = []
    private var panelVisible = false
    private var panelSelectionIndex = 0
    private var syncingPanel = false
    private var selecting = false
    private var directMode = false
    private var commitOnPick = true
    private var autoCommitOnSentenceEnd = true
    private var autoCommitOnFocusOut = true
    private var shiftSpaceFullwidth = true
    private var lastDisplayText = ""
    private let replacement = NSRange(location: NSNotFound, length: 0)

    private let neuralCondition = NSCondition()
    private var neuralGeneration: UInt64 = 0
    private var pendingNeural: (revision: UInt64, generation: UInt64)?
    private var readyNeural: (revision: UInt64, generation: UInt64, surface: String)?
    private var liveConversionWorkItem: DispatchWorkItem?
    private var liveConversionGeneration: UInt64 = 0

    override init!(server: IMKServer!, delegate: Any!, client inputClient: Any!) {
        super.init(server: server, delegate: delegate, client: inputClient)
        panel = IMKCandidates(server: server, panelType: IMKCandidatePanelType(kIMKSingleColumnScrollingCandidatePanel))
        Self.sharedLock.lock()
        directMode = Self.sharedDirectMode
        Self.sharedLock.unlock()
    }

    deinit {
        liveConversionWorkItem?.cancel()
        kotoha_session_free(session)
    }

    override func activateServer(_ sender: Any!) {
        super.activateServer(sender)
        Self.sharedLock.lock()
        directMode = Self.sharedDirectMode
        Self.sharedLock.unlock()
        if let client = sender as? IMKTextInput {
            selectSystemInputMode(directMode ? Self.romanModeID : Self.japaneseModeID, client: client)
        }
    }

    override func setValue(_ value: Any!, forTag tag: Int, client sender: Any!) {
        if tag == Int(kTextServiceInputModePropertyTag), let mode = value as? String {
            let isRoman = (mode == Self.romanModeID) || mode.hasSuffix(".Roman")
            if isRoman != directMode {
                if isRoman { commitComposition(sender) }
                setDirectModeState(isRoman)
            }
        }
        super.setValue(value, forTag: tag, client: sender)
    }

    override func value(forTag tag: Int, client sender: Any!) -> Any! {
        if tag == Int(kTextServiceInputModePropertyTag) {
            return (directMode ? Self.romanModeID : Self.japaneseModeID) as NSString
        }
        return super.value(forTag: tag, client: sender)
    }

    override func candidates(_ sender: Any!) -> [Any]! { choices }

    override func candidateSelectionChanged(_ candidateString: NSAttributedString!) {
        guard !syncingPanel, let value = candidateString?.string,
              let index = choices.firstIndex(of: value) else { return }
        panelSelectionIndex = index
    }

    override func candidateSelected(_ candidateString: NSAttributedString!) {
        guard let value = candidateString?.string, let index = choices.firstIndex(of: value),
              let client = client() else { return }
        _ = pick(index, client)
    }

    private func setDirectModeState(_ roman: Bool) {
        directMode = roman
        Self.sharedLock.lock()
        Self.sharedDirectMode = roman
        Self.sharedLock.unlock()
    }

    private func selectSystemInputMode(_ modeID: String, client: IMKTextInput?) {
        let query = [kTISPropertyInputSourceID as String: modeID] as CFDictionary
        if let list = TISCreateInputSourceList(query, false)?.takeRetainedValue() as? [TISInputSource],
           let source = list.first {
            TISSelectInputSource(source)
            return
        }
        if let client = client as AnyObject? {
            let selector = NSSelectorFromString("selectInputMode:")
            if client.responds(to: selector) {
                _ = client.perform(selector, with: modeID)
            }
        }
    }

    private func switchInputMode(roman: Bool, client: IMKTextInput) {
        if roman {
            commitComposition(client)
        }
        setDirectModeState(roman)
        selectSystemInputMode(roman ? Self.romanModeID : Self.japaneseModeID, client: client)
    }

    private func invalidateNeural() {
        liveConversionWorkItem?.cancel()
        liveConversionWorkItem = nil
        liveConversionGeneration &+= 1
        neuralCondition.lock()
        neuralGeneration &+= 1
        pendingNeural = nil
        readyNeural = nil
        neuralCondition.broadcast()
        neuralCondition.unlock()
    }

    private func pick(_ index: Int, _ client: IMKTextInput) -> Bool {
        guard choices.indices.contains(index), let session = session else { return false }
        invalidateNeural()
        guard let view = takeView(kotoha_session_select_candidate(session, index)) else { return false }
        let segments = view["segments"] as? [[String: Any]] ?? []
        let focused = view["focused_segment"] as? Int ?? 0
        if segments.count <= 1 || focused + 1 >= segments.count {
            guard applyView(view, client) else { return false }
            if commitOnPick { commitComposition(client) }
            return true
        }
        return update(kotoha_session_next_segment(session), client)
    }

    private func hideCandidates() {
        selecting = false
        choices = []
        displayedChoices = []
        panelVisible = false
        panelSelectionIndex = 0
        panel?.hide()
    }

    private func sendPanelArrowSteps(_ steps: Int, panel: IMKCandidates) {
        guard steps != 0 else { return }
        let down = steps > 0
        let count = abs(steps)
        let keyCode: UInt16 = down ? 125 : 126
        let char = down ? "\u{F701}" : "\u{F700}"
        syncingPanel = true
        defer { syncingPanel = false }
        for _ in 0..<count {
            if let arrow = NSEvent.keyEvent(
                with: .keyDown,
                location: .zero,
                modifierFlags: [],
                timestamp: ProcessInfo.processInfo.systemUptime,
                windowNumber: 0,
                context: nil,
                characters: char,
                charactersIgnoringModifiers: char,
                isARepeat: false,
                keyCode: keyCode
            ) {
                panel.interpretKeyEvents([arrow])
            }
        }
    }

    private func syncCandidatePanel(targetIndex: Int?) {
        guard selecting, !choices.isEmpty, let panel = panel else {
            hideCandidates()
            return
        }
        let reloaded = !panelVisible || displayedChoices != choices
        if reloaded {
            panel.update()
            panel.show(IMKCandidatesLocationHint(kIMKLocateCandidatesBelowHint))
            displayedChoices = choices
            panelVisible = true
            panelSelectionIndex = 0
        }
        guard let target = targetIndex, choices.indices.contains(target) else { return }

        // Probe whether IMKCandidates identifier selection actually works on this macOS version.
        let targetId = panel.candidateIdentifier(atLineNumber: target)
        let zeroId = target == 0 ? targetId : panel.candidateIdentifier(atLineNumber: 0)
        if targetId != NSNotFound && (target == 0 || targetId != zeroId) {
            syncingPanel = true
            let ok = panel.selectCandidate(withIdentifier: targetId)
            syncingPanel = false
            let actualLine = panel.lineNumberForCandidate(withIdentifier: panel.selectedCandidate())
            if ok && actualLine == target {
                panelSelectionIndex = target
                return
            }
        }

        let currentLine = panelSelectionIndex
        if currentLine != target {
            sendPanelArrowSteps(target - currentLine, panel: panel)
            panelSelectionIndex = target
        }
    }

    private func applyView(_ view: [String: Any], _ client: IMKTextInput) -> Bool {
        guard view["passthrough"] as? Bool != true else { hideCandidates(); return false }
        let text = view["display_text"] as? String ?? ""
        lastDisplayText = text
        let cursor = max(0, view["cursor_char"] as? Int ?? text.unicodeScalars.count)
        let caret = String(text.unicodeScalars.prefix(cursor)).utf16.count
        client.setMarkedText(text, selectionRange: NSRange(location: caret, length: 0),
                             replacementRange: replacement)
        let prefs = view["runtime_prefs"] as? [String: Any]
        commitOnPick = prefs?["auto_commit_on_candidate_pick"] as? Bool ?? true
        autoCommitOnSentenceEnd = prefs?["auto_commit_on_sentence_end"] as? Bool ?? true
        autoCommitOnFocusOut = prefs?["auto_commit_on_focus_out"] as? Bool ?? true
        shiftSpaceFullwidth = prefs?["shift_space_fullwidth"] as? Bool ?? true
        selecting = view["mode"] as? String == "Selecting"
        choices = view["candidates"] as? [String] ?? []
        if selecting && !choices.isEmpty {
            syncCandidatePanel(targetIndex: view["candidate_index"] as? Int)
        } else {
            hideCandidates()
        }
        return true
    }

    private func update(_ response: UnsafeMutablePointer<CChar>?, _ client: IMKTextInput,
                        invalidate: Bool = true) -> Bool {
        if invalidate { invalidateNeural() }
        guard let view = takeView(response) else { return false }
        let updated = applyView(view, client)
        if updated && view["mode"] as? String == "LiveComposing" {
            scheduleDelayedLiveConversion(client)
        }
        return updated
    }

    private func scheduleDelayedLiveConversion(_ client: IMKTextInput) {
        liveConversionWorkItem?.cancel()
        liveConversionGeneration &+= 1
        let gen = liveConversionGeneration
        let item = DispatchWorkItem { [weak self] in
            guard let self = self, let session = self.session, !self.directMode,
                  self.liveConversionGeneration == gen,
                  !IsSecureEventInputEnabled(),
                  kotoha_session_is_composing(session), !self.selecting else { return }
            guard let view = takeView(kotoha_session_reload_config(session)) else { return }
            guard view["mode"] as? String == "LiveComposing",
                  let reading = view["reading"] as? String,
                  isShortPureHiragana(reading) else { return }
            let newDisplay = view["display_text"] as? String ?? ""
            if newDisplay != self.lastDisplayText {
                _ = self.applyView(view, client)
            }
            self.dispatchNeural(client)
        }
        liveConversionWorkItem = item
        DispatchQueue.main.asyncAfter(deadline: .now() + .milliseconds(228), execute: item)
    }

    private func dispatchNeural(_ client: IMKTextInput) {
        guard Engine.shared.hasNeural, let session = session, !IsSecureEventInputEnabled() else { return }
        guard let request = takeString(kotoha_session_prepare_neural(session)),
              let reqObj = try? JSONSerialization.jsonObject(with: Data(request.utf8)) as? [String: Any],
              let rev = (reqObj["revision"] as? NSNumber)?.uint64Value else { return }

        neuralCondition.lock()
        neuralGeneration &+= 1
        let generation = neuralGeneration
        pendingNeural = (rev, generation)
        readyNeural = nil
        neuralCondition.unlock()

        Engine.shared.submitNeural(request: request) { [weak self] resultRev, surface in
            guard let self = self else { return }
            self.neuralCondition.lock()
            let matchesCurrent = self.neuralGeneration == generation && resultRev == rev
            if matchesCurrent, let surface = surface, !surface.isEmpty {
                self.readyNeural = (resultRev, generation, surface)
            } else if matchesCurrent {
                self.pendingNeural = nil
            }
            self.neuralCondition.broadcast()
            self.neuralCondition.unlock()

            guard matchesCurrent, let surface = surface, !surface.isEmpty else { return }
            DispatchQueue.main.async { [weak self] in
                guard let self = self, !IsSecureEventInputEnabled() else { return }
                self.applyReadyNeural(expectedGeneration: generation, client: client)
            }
        }
    }

    @discardableResult
    private func applyReadyNeural(expectedGeneration: UInt64? = nil, client: IMKTextInput) -> Bool {
        guard let session = session else { return false }
        neuralCondition.lock()
        let ready = readyNeural
        let currentGen = neuralGeneration
        if let expected = expectedGeneration, expected != currentGen {
            neuralCondition.unlock()
            return false
        }
        guard let item = ready, item.generation == currentGen else {
            neuralCondition.unlock()
            return false
        }
        readyNeural = nil
        pendingNeural = nil
        neuralCondition.unlock()

        guard let view = takeView(kotoha_session_apply_neural(session, item.revision, item.surface)) else {
            return false
        }
        return applyView(view, client)
    }

    private func waitAndApplyNeuralForCommit(_ client: IMKTextInput) {
        guard Engine.shared.hasNeural, !IsSecureEventInputEnabled() else { return }
        neuralCondition.lock()
        let deadline = Date().addingTimeInterval(0.015)
        while readyNeural == nil && pendingNeural != nil {
            if !neuralCondition.wait(until: deadline) { break }
        }
        let gen = neuralGeneration
        neuralCondition.unlock()
        _ = applyReadyNeural(expectedGeneration: gen, client: client)
    }

    private func surroundingLeft(_ client: IMKTextInput) -> String {
        let selection = client.selectedRange()
        let marked = client.markedRange()
        let anchor: Int
        if marked.location != NSNotFound && marked.length > 0 {
            anchor = marked.location
        } else if selection.location != NSNotFound {
            anchor = selection.location
        } else {
            return ""
        }
        guard anchor > 0 else { return "" }
        let len = min(anchor, 256)
        let range = NSRange(location: anchor - len, length: len)
        return client.attributedSubstring(from: range)?.string ?? ""
    }

    private func commitWithNeuralWait(_ client: IMKTextInput, waitNeural: Bool) {
        guard let session = session, kotoha_session_is_composing(session) else { return }
        if waitNeural { waitAndApplyNeuralForCommit(client) }
        invalidateNeural()
        if let text = takeView(kotoha_session_commit(session))?["text"] as? String {
            client.insertText(text, replacementRange: replacement)
        }
        lastDisplayText = ""
        hideCandidates()
    }

    override func commitComposition(_ sender: Any!) {
        guard let client = (sender as? IMKTextInput) ?? self.client() else { return }
        commitWithNeuralWait(client, waitNeural: false)
    }

    override func deactivateServer(_ sender: Any!) {
        if let session = session, kotoha_session_is_composing(session), autoCommitOnFocusOut {
            commitComposition(sender)
        }
        invalidateNeural()
        _ = takeString(kotoha_session_reset(session))
        lastDisplayText = ""
        hideCandidates()
        super.deactivateServer(sender)
    }

    private func convertAndDispatchNeural(_ client: IMKTextInput) -> Bool {
        let wasSelecting = selecting
        let updated = update(kotoha_session_convert_fast(session), client)
        if updated && !wasSelecting && selecting {
            dispatchNeural(client)
        }
        return updated
    }

    override func handle(_ event: NSEvent!, client sender: Any!) -> Bool {
        guard let event = event, event.type == .keyDown, let session = session,
              let client = sender as? IMKTextInput else { return false }

        // Handle JIS Eisu (102) and Kana (104) before directMode/passthrough checks
        // so these keys never fall through to the application as a Space character.
        let mods = event.modifierFlags.intersection([.command, .control, .option])
        if mods.isEmpty {
            if event.keyCode == Self.jisEisuKeyCode {
                switchInputMode(roman: true, client: client)
                return true
            }
            if event.keyCode == Self.jisKanaKeyCode {
                switchInputMode(roman: false, client: client)
                return true
            }
        }

        if directMode {
            return false
        }

        let secure = IsSecureEventInputEnabled()
        let leftContext = secure ? "" : surroundingLeft(client)
        kotoha_session_set_context(session, client.bundleIdentifier() ?? "", leftContext, secure)
        if secure { hideCandidates(); return false }
        if !mods.isEmpty { return false }

        let composing = kotoha_session_is_composing(session)
        let shift = event.modifierFlags.contains(.shift)

        switch event.keyCode {
        case 36, 76: // Return, keypad Enter
            guard composing else { return false }
            commitWithNeuralWait(client, waitNeural: true)
            return true
        case 49 where selecting && shift:
            return update(kotoha_session_prev_candidate(session), client)
        case 49 where selecting:
            return update(kotoha_session_next_candidate(session), client)
        case 49 where composing:
            return convertAndDispatchNeural(client)
        case 49 where !composing && shift && shiftSpaceFullwidth:
            client.insertText("\u{3000}", replacementRange: replacement)
            return true
        case 48 where composing:
            if shift && selecting {
                return update(kotoha_session_prev_candidate(session), client)
            }
            if !shift, let tabView = takeView(kotoha_session_tab_complete(session)) {
                invalidateNeural()
                return applyView(tabView, client)
            }
            if selecting {
                return update(kotoha_session_next_candidate(session), client)
            }
            return convertAndDispatchNeural(client)
        case 53 where composing:
            return update(kotoha_session_escape(session), client)
        case 51 where composing:
            if selecting {
                return update(kotoha_session_escape(session), client)
            }
            let updated = update(kotoha_session_backspace(session), client)
            if updated { dispatchNeural(client) }
            return updated
        case 117 where composing && !selecting: // Forward Delete
            let updated = update(kotoha_session_delete(session), client)
            if updated { dispatchNeural(client) }
            return updated
        case 115 where composing && !selecting: // Home
            return update(kotoha_session_cursor_home(session), client)
        case 119 where composing && !selecting: // End
            return update(kotoha_session_cursor_end(session), client)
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
            guard composing else { return false }
            if selecting {
                return update(event.keyCode == 125 ? kotoha_session_next_candidate(session)
                                                   : kotoha_session_prev_candidate(session), client)
            }
            if event.keyCode == 125 {
                return convertAndDispatchNeural(client)
            }
            guard update(kotoha_session_convert_fast(session), client) else { return false }
            return update(kotoha_session_prev_candidate(session), client)
        case Self.jisYenKeyCode where event.characters == "¥":
            guard composing else { return false }
            commitWithNeuralWait(client, waitNeural: true)
            client.insertText("¥", replacementRange: replacement)
            return true
        default:
            let scriptKeys: [UInt16] = [97, 98, 100, 101, 109] // F6 ... F10
            if composing, let kind = scriptKeys.firstIndex(of: event.keyCode) {
                return update(kotoha_session_convert_script(session, UInt8(kind)), client)
            }
            guard let bytes = event.characters?.utf8, bytes.count == 1,
                  let ascii = bytes.first, (33...126).contains(ascii) else { return false }
            if selecting && (49...57).contains(ascii) { return pick(Int(ascii - 49), client) }
            if selecting {
                commitWithNeuralWait(client, waitNeural: true)
            } else if composing && autoCommitOnSentenceEnd
                        && endsWithSentenceTerminal(lastDisplayText)
                        && !numericTerminalContinuation(lastDisplayText)
                        && !sentenceContinuationAscii(ascii) {
                commitWithNeuralWait(client, waitNeural: true)
            }
            invalidateNeural()
            guard let view = takeView(kotoha_session_key_ascii(session, ascii)) else { return false }
            let updated = applyView(view, client)
            if updated {
                if view["mode"] as? String == "LiveComposing" {
                    scheduleDelayedLiveConversion(client)
                }
                dispatchNeural(client)
                if autoCommitOnSentenceEnd && shouldAutoCommitOnPunctuation(view, ascii) {
                    commitWithNeuralWait(client, waitNeural: true)
                }
            }
            return updated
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
