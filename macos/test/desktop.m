// Types into a standard text view through the installed input method.
#import <Carbon/Carbon.h>
#import <Cocoa/Cocoa.h>

static NSString *const JAPANESE = @"site.kotoha.inputmethod.Kotoha.Japanese";

static NSWindow *window;
static NSTextView *view;

static void pump(double seconds) {
    NSDate *end = [NSDate dateWithTimeIntervalSinceNow:seconds];
    while (end.timeIntervalSinceNow > 0) {
        @autoreleasepool {
            NSEvent *e = [NSApp nextEventMatchingMask:NSEventMaskAny
                                            untilDate:[NSDate dateWithTimeIntervalSinceNow:0.01]
                                               inMode:NSDefaultRunLoopMode
                                              dequeue:YES];
            if (e) [NSApp sendEvent:e];
        }
    }
}

static void press(CGKeyCode code, NSString *text, NSEventModifierFlags mods, NSString *plain) {
    for (int up = 0; up < 2; up++) {
        NSEvent *e = [NSEvent keyEventWithType:up ? NSEventTypeKeyUp : NSEventTypeKeyDown
                                      location:NSZeroPoint
                                 modifierFlags:mods
                                     timestamp:NSProcessInfo.processInfo.systemUptime
                                  windowNumber:window.windowNumber
                                       context:nil
                                    characters:text
                   charactersIgnoringModifiers:plain
                                     isARepeat:NO
                                       keyCode:code];
        [window sendEvent:e];
        pump(0.03);
    }
}

// `\r`, `\b` and space are the keys of that name.
static void type(const char *keys) {
    static const CGKeyCode letters[] = {
        kVK_ANSI_A, kVK_ANSI_B, kVK_ANSI_C, kVK_ANSI_D, kVK_ANSI_E, kVK_ANSI_F, kVK_ANSI_G, kVK_ANSI_H, kVK_ANSI_I,
        kVK_ANSI_J, kVK_ANSI_K, kVK_ANSI_L, kVK_ANSI_M, kVK_ANSI_N, kVK_ANSI_O, kVK_ANSI_P, kVK_ANSI_Q, kVK_ANSI_R,
        kVK_ANSI_S, kVK_ANSI_T, kVK_ANSI_U, kVK_ANSI_V, kVK_ANSI_W, kVK_ANSI_X, kVK_ANSI_Y, kVK_ANSI_Z};
    for (; *keys; keys++) {
        NSString *s = *keys == '\b' ? @"\x7f" : [NSString stringWithFormat:@"%c", *keys];
        CGKeyCode code = *keys == '\r' ? kVK_Return : *keys == '\b' ? kVK_Delete : *keys == ' ' ? kVK_Space : letters[*keys - 'a'];
        press(code, s, 0, s);
    }
    pump(0.4);
}

static void capture(const char *name) {
    pump(0.3);
    char command[128];
    snprintf(command, sizeof command, "/usr/sbin/screencapture -x desktop-%s.png", name);
    if (system(command)) fprintf(stderr, "No screenshot of %s\n", name);
}

static bool expect(const char *what, NSString *wanted) {
    bool ok = [view.string isEqualToString:wanted] && !view.hasMarkedText;
    printf("%s %s: [%s]%s\n", ok ? "ok  " : "FAIL", what, view.string.UTF8String, view.hasMarkedText ? " unfinished" : "");
    if (!ok) capture("failure");
    return ok;
}

static void clear(void) {
    [view.inputContext discardMarkedText];
    view.string = @"";
}

static bool check(const char *keys, NSString *wanted) {
    clear();
    type(keys);
    return expect(keys, wanted);
}

static bool select_mode(NSString *mode) {
    NSDictionary *which = @{(__bridge NSString *)kTISPropertyInputSourceID : mode};
    NSArray *found = CFBridgingRelease(TISCreateInputSourceList((__bridge CFDictionaryRef)which, false));
    OSStatus status = found.count ? TISSelectInputSource((__bridge TISInputSourceRef)found[0]) : -1;
    if (status) fprintf(stderr, "Cannot select %s (%d)\n", mode.UTF8String, (int)status);
    pump(1.5);
    return !status;
}

static NSString *current_mode(void) {
    TISInputSourceRef s = TISCopyCurrentKeyboardInputSource();
    NSString *mode = (__bridge NSString *)TISGetInputSourceProperty(s, kTISPropertyInputSourceID);
    mode = [mode copy];
    CFRelease(s);
    return mode;
}

int main(void) {
    @autoreleasepool {
        [NSApplication sharedApplication];
        NSApp.activationPolicy = NSApplicationActivationPolicyRegular;
        window = [[NSWindow alloc] initWithContentRect:NSMakeRect(200, 400, 640, 160)
                                             styleMask:NSWindowStyleMaskTitled
                                               backing:NSBackingStoreBuffered
                                                 defer:NO];
        view = [[NSTextView alloc] initWithFrame:window.contentView.bounds];
        view.font = [NSFont systemFontOfSize:24];
        window.contentView = view;
        [NSApp finishLaunching];
        [window makeKeyAndOrderFront:nil];
        [window makeFirstResponder:view];
        [NSApp activateIgnoringOtherApps:YES];
        pump(1);
        if (!select_mode(JAPANESE)) return 2;
        printf("active %d, key %d, mode %s\n", NSApp.active, window.keyWindow, current_mode().UTF8String);
        // The first key starts the input method.
        type("a\r");
        pump(3);

        bool ok = check("kyouhaiitenkidesune\r", @"今日はいい天気ですね");
        ok &= check("ax\b\r", @"あ");

        clear();
        type("hashi \r");
        NSString *first = [view.string copy];

        clear();
        type("hashi");
        capture("typing");
        type(" ");
        capture("first");
        type(" ");
        capture("second");
        type("\r");
        NSString *second = view.string;
        bool other = [@[ @"橋", @"箸", @"端" ] containsObject:second] && ![second isEqualToString:first] && !view.hasMarkedText;
        printf("%s second candidate: [%s] -> [%s]\n", other ? "ok  " : "FAIL", first.UTF8String, second.UTF8String);
        ok &= other;

        clear();
        type("nihongo\r");
        press(kVK_Delete, @"\x7f", NSEventModifierFlagControl, @"\x7f");
        pump(0.4);
        bool undone = view.hasMarkedText && view.string.length == view.markedRange.length;
        printf("%s undo: [%s]\n", undone ? "ok  " : "FAIL", view.string.UTF8String);
        ok &= undone;
        press(kVK_ANSI_K, @"\x0b", NSEventModifierFlagControl, @"k");
        type("\r");
        ok &= expect("Control-K", @"ニホンゴ");

        clear();
        type("a");
        press(kVK_ANSI_S, @"s", NSEventModifierFlagCommand, @"s");
        pump(0.4);
        ok &= expect("Command-S", @"あ");

        // Leaving Japanese input commits what is there.
        clear();
        type("a");
        press(kVK_JIS_Eisu, @"", 0, @"");
        pump(1);
        type("abc");
        ok &= expect("Eisu", @"あabc");
        press(kVK_JIS_Kana, @"", 0, @"");
        pump(1);
        ok &= check("ka\r", @"か");
        return !ok;
    }
}
