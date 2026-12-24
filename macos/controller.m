// Carries keys to the engine and its text back to the application.
#import "app.h"

#import <Carbon/Carbon.h>

// Enough for the model, which reads 40 characters.
#define CONTEXT_UNITS 96

enum { SHIFT = 1, CONTROL = 4, OPTION = 8, COMMAND = 64 };

static const NSRange NOWHERE = {NSNotFound, 0};
static NSString *const JAPANESE = @"site.kotoha.inputmethod.Kotoha.Japanese";
static NSString *const ROMAN = @"site.kotoha.inputmethod.Kotoha.Roman";

// The system keeps one input mode for all applications.
static bool roman;

static uint32_t modifiers(NSEvent *event) {
    NSEventModifierFlags f = event.modifierFlags;
    return (f & NSEventModifierFlagShift ? SHIFT : 0) | (f & NSEventModifierFlagControl ? CONTROL : 0) |
           (f & NSEventModifierFlagOption ? OPTION : 0) | (f & NSEventModifierFlagCommand ? COMMAND : 0);
}

// Translates to an X keysym, or 0.
static uint32_t symbol(NSEvent *event, uint32_t mods) {
    switch (event.keyCode) {
        case kVK_Space: return 0x20;
        case kVK_Delete: return 0xff08;
        case kVK_Tab: return 0xff09;
        case kVK_Return: return 0xff0d;
        case kVK_ANSI_KeypadEnter: return 0xff8d;
        case kVK_Escape: return 0xff1b;
        case kVK_Home: return 0xff50;
        case kVK_LeftArrow: return 0xff51;
        case kVK_UpArrow: return 0xff52;
        case kVK_RightArrow: return 0xff53;
        case kVK_DownArrow: return 0xff54;
        case kVK_PageUp: return 0xff55;
        case kVK_PageDown: return 0xff56;
        case kVK_End: return 0xff57;
        case kVK_ForwardDelete: return 0xffff;
        case kVK_F6: return 0xffc3;
        case kVK_F7: return 0xffc4;
        case kVK_F8: return 0xffc5;
        case kVK_F9: return 0xffc6;
        case kVK_F10: return 0xffc7;
        default: break;
    }
    // With Control held, `characters` is a control code.
    NSString *s = mods & CONTROL ? event.charactersIgnoringModifiers.lowercaseString : event.characters;
    if (!s.length) return 0;
    uint32_t c = [s characterAtIndex:0];
    // AppKit numbers function keys from U+F700 in the private area.
    if (c < 0x20 || c == 0x7f || (c >= 0xf700 && c <= 0xf8ff)) return 0;
    if (s.length > 1 && CFStringIsSurrogateHighCharacter((UniChar)c))
        c = CFStringGetLongCharacterForSurrogatePair((UniChar)c, [s characterAtIndex:1]);
    return c < 0x100 ? c : 0x1000000 | c;
}

// The shortcuts of the built-in Japanese input method, as function keys.
static uint32_t shortcut(uint32_t sym) {
    switch (sym) {
        case 'j': return 0xffc3;
        case 'k': return 0xffc4;
        case ';': return 0xffc5;
        case 'l': return 0xffc6;
        case ':':
        case '\'': return 0xffc7;
        default: return 0;
    }
}

@implementation KotohaController {
    KtSession *_session;
    NSString *_before;  // Text ahead of the cursor when typing began, or nil.
    NSUInteger _at;     // Where `_before` ends in the document.
    BOOL _marked;
}

- (instancetype)initWithServer:(IMKServer *)server delegate:(id)delegate client:(id)client {
    if ((self = [super initWithServer:server delegate:delegate client:client])) _session = kt_session_new();
    return self;
}

- (void)dealloc {
    kt_session_free(_session);
}

- (const KtView *)view {
    return kt_session_view(engine, _session);
}

// Keys

- (NSUInteger)recognizedEvents:(id)sender {
    return NSEventMaskKeyDown;
}

- (BOOL)handleEvent:(NSEvent *)event client:(id)client {
    if (event.type != NSEventTypeKeyDown) return NO;
    front = self;
    // A held commit goes first; this key may belong to the application.
    if (kt_session_release(engine, _session)) [self show:client];
    if (event.keyCode == kVK_JIS_Eisu || event.keyCode == kVK_JIS_Kana) {
        [self commitComposition:client];
        [client selectInputMode:event.keyCode == kVK_JIS_Eisu ? ROMAN : JAPANESE];
        return YES;
    }
    if (roman) return NO;
    uint32_t mods = modifiers(event), sym = symbol(event, mods);
    // Menu shortcuts act on the finished text.
    if (mods & COMMAND) {
        [self commitComposition:client];
        return NO;
    }
    if (!kt_session_active(_session)) {
        [self look:client];
    } else if ((mods & ~SHIFT) == CONTROL && shortcut(sym)) {
        sym = shortcut(sym);
        mods = 0;
    }
    bool used = kt_session_key(engine, _session, sym, mods);
    if (used) [self show:client];
    [self arm];
    return used;
}

- (void)look:(id<IMKTextInput>)client {
    NSRange cursor = [client selectedRange];
    _before = nil;
    if (cursor.location != NSNotFound) {
        NSUInteger n = MIN(cursor.location, CONTEXT_UNITS);
        _at = cursor.location;
        _before = n ? [client attributedSubstringFromRange:NSMakeRange(_at - n, n)].string : @"";
        // The cut may split a pair, and half of one has no UTF-8 form.
        if (_before.length && CFStringIsSurrogateLowCharacter([_before characterAtIndex:0]))
            _before = [_before substringFromIndex:1];
    }
    kt_session_context(_session, _before.UTF8String);
    kt_session_private(_session, IsSecureEventInputEnabled());
}

- (void)arm {
    [NSObject cancelPreviousPerformRequestsWithTarget:self selector:@selector(tick) object:nil];
    int wait = kt_session_wait(_session);
    if (wait > 0) [self performSelector:@selector(tick) withObject:nil afterDelay:wait / 1000.0];
}

- (void)tick {
    if (kt_session_tick(engine, _session)) [self show:self.client];
}

- (void)poll {
    if (!kt_session_poll(engine, _session)) return;
    [self show:self.client];
    [self arm];
}

- (void)pick:(int)row {
    kt_session_pick(engine, _session, row);
    [self show:self.client];
    [self arm];
}

// Text

// The last `chars` characters before the cursor.
- (NSRange)tail:(int)chars {
    NSUInteger from = _before.length;
    for (; chars > 0 && from > 0; chars--) {
        from--;
        if (from > 0 && CFStringIsSurrogateLowCharacter([_before characterAtIndex:from])) from--;
    }
    NSUInteger n = _before.length - from;
    return n && n <= _at ? NSMakeRange(_at - n, n) : NOWHERE;
}

- (void)show:(id<IMKTextInput>)client {
    const KtView *v = self.view;
    NSRange replace = v->delete_before > 0 ? [self tail:v->delete_before] : NOWHERE;
    NSMutableAttributedString *text = [NSMutableAttributedString new];
    NSUInteger caret = 0, focus = 0;
    int bytes = 0, clause = 0;
    for (int i = 0; i < v->n_spans; i++) {
        const KtSpan *span = &v->spans[i];
        NSString *part = @(span->text);
        int len = (int)strlen(span->text), inside = MIN(v->caret - bytes, len);
        if (inside > 0)
            caret += [[NSString alloc] initWithBytes:span->text length:inside encoding:NSUTF8StringEncoding].length;
        if (span->style == KT_FOCUS) focus = text.length;
        // Romaji in progress belongs to the text around it.
        if (i && span->style != KT_PENDING && v->spans[i - 1].style != KT_PENDING) clause++;
        NSUnderlineStyle line = span->style == KT_FOCUS ? NSUnderlineStyleThick : NSUnderlineStyleSingle;
        NSDictionary *look = @{NSUnderlineStyleAttributeName : @(line), NSMarkedClauseSegmentAttributeName : @(clause)};
        [text appendAttributedString:[[NSAttributedString alloc] initWithString:part attributes:look]];
        bytes += len;
    }
    if (*v->commit) {
        [client insertText:@(v->commit) replacementRange:replace];
        replace = NOWHERE;
        _marked = NO;
    }
    if (text.length || _marked || replace.location != NSNotFound)
        [client setMarkedText:text selectionRange:NSMakeRange(caret, 0) replacementRange:replace];
    _marked = text.length > 0;
    if (front != self) return;
    if (_marked) window_show([self line:client at:focus], [client windowLevel]);
    else window_hide();
}

// Screen rectangle of the text line at an offset into the marked text.
- (NSRect)line:(id<IMKTextInput>)client at:(NSUInteger)offset {
    NSRect r = NSZeroRect;
    [client attributesForCharacterIndex:offset lineHeightRectangle:&r];
    if (r.size.height > 0) return r;
    NSRange marked = [client markedRange];
    if (marked.location != NSNotFound)
        r = [client firstRectForCharacterRange:NSMakeRange(marked.location + offset, 0) actualRange:NULL];
    if (r.size.height > 0) return r;
    // Some applications never say where the text is.
    r.origin = NSEvent.mouseLocation;
    r.size = NSMakeSize(1, 1);
    return r;
}

// Focus and mode

- (void)commitComposition:(id)sender {
    [NSObject cancelPreviousPerformRequestsWithTarget:self selector:@selector(tick) object:nil];
    if (!kt_session_active(_session)) return;
    kt_session_flush(engine, _session);
    [self show:sender ?: self.client];
}

- (void)activateServer:(id)sender {
    [super activateServer:sender];
    // The previous field may be deactivated only after this.
    window_hide();
    front = self;
}

- (void)deactivateServer:(id)sender {
    [self commitComposition:sender];
    kt_session_reset(_session);
    kt_session_context(_session, NULL);
    _before = nil;
    if (front == self) {
        window_hide();
        front = nil;
    }
    [super deactivateServer:sender];
}

- (void)setValue:(id)value forTag:(long)tag client:(id)sender {
    if (tag == kTextServiceInputModePropertyTag && [value isKindOfClass:NSString.class]) {
        bool next = [value isEqualToString:ROMAN];
        if (next && !roman) [self commitComposition:sender];
        roman = next;
    }
    [super setValue:value forTag:tag client:sender];
}

// Menu

- (NSMenu *)menu {
    NSMenu *menu = [NSMenu new];
    [menu addItemWithTitle:@"設定ファイルを開く" action:@selector(openSettings:) keyEquivalent:@""];
    [menu addItemWithTitle:@"設定を反映する" action:@selector(applySettings:) keyEquivalent:@""];
    return menu;
}

- (void)openSettings:(id)sender {
    NSURL *file = [NSURL fileURLWithPath:[support_folder() stringByAppendingPathComponent:@"kotoha.conf"]];
    NSURL *sample = [NSBundle.mainBundle URLForResource:@"kotoha.conf" withExtension:@"example"];
    // Fails harmlessly when the user already has a file.
    [NSFileManager.defaultManager copyItemAtURL:sample toURL:file error:nil];
    NSURL *editor = [NSWorkspace.sharedWorkspace URLForApplicationWithBundleIdentifier:@"com.apple.TextEdit"];
    if (editor)
        [NSWorkspace.sharedWorkspace openURLs:@[ file ]
                         withApplicationAtURL:editor
                                configuration:[NSWorkspaceOpenConfiguration configuration]
                            completionHandler:nil];
}

// macOS starts the input method again as soon as it is needed.
- (void)applySettings:(id)sender {
    [self commitComposition:self.client];
    [NSApp terminate:nil];
}

@end
