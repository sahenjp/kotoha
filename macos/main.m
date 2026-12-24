#import "app.h"

#import <Carbon/Carbon.h>
#include <signal.h>

KtEngine *engine;
Settings settings;
__weak KotohaController *front;

NSString *support_folder(void) {
    NSURL *base = [NSFileManager.defaultManager URLForDirectory:NSApplicationSupportDirectory
                                                       inDomain:NSUserDomainMask
                                              appropriateForURL:nil
                                                         create:YES
                                                          error:nil];
    NSString *path = [base.path stringByAppendingPathComponent:@"Kotoha"];
    [NSFileManager.defaultManager createDirectoryAtPath:path
                            withIntermediateDirectories:YES
                                             attributes:@{NSFilePosixPermissions : @0700}
                                                  error:nil];
    return path;
}

static bool open_engine(void) {
    NSBundle *bundle = NSBundle.mainBundle;
    NSString *support = support_folder();
    snprintf(settings.font, sizeof settings.font, "HiraginoSans-W4");
    settings_load(&settings, [support stringByAppendingPathComponent:@"kotoha.conf"].fileSystemRepresentation);

    NSString *model = nil;
    for (NSString *name in @[ @"kotoha-ultra-90m-v1-Q8_0", @"kotoha-ultra-90m-v1-Q4_K_M" ])
        if (!model) model = [bundle pathForResource:name ofType:@"gguf"];
    // Not in MacOS/, where its name would collide with the app's on a
    // case-insensitive volume.
    NSString *program = [bundle.bundlePath stringByAppendingPathComponent:@"Contents/Helpers/kotoha"];
    engine = kt_engine_new([bundle pathForResource:@"kotoha" ofType:@"dict"].fileSystemRepresentation,
                           [support stringByAppendingPathComponent:@"memory.tsv"].fileSystemRepresentation,
                           program.fileSystemRepresentation,
                           settings.engine.neural ? model.fileSystemRepresentation : NULL, settings.gpu);
    if (!engine) return false;
    kt_engine_config(engine, &settings.engine);

    static dispatch_source_t replies;
    intptr_t event = kt_engine_event(engine);
    if (event < 0) return true;
    replies = dispatch_source_create(DISPATCH_SOURCE_TYPE_READ, (uintptr_t)event, 0, dispatch_get_main_queue());
    dispatch_source_set_event_handler(replies, ^{
        kt_engine_drain(engine);
        [front poll];
    });
    dispatch_resume(replies);
    return true;
}

// Adds the input modes to the user's list, which otherwise takes a new login.
static int install(void) {
    OSStatus status = TISRegisterInputSource((__bridge CFURLRef)NSBundle.mainBundle.bundleURL);
    if (status) {
        fprintf(stderr, "Kotoha: cannot register (%d)\n", (int)status);
        return 1;
    }
    NSDictionary *mine = @{(__bridge NSString *)kTISPropertyBundleID : NSBundle.mainBundle.bundleIdentifier};
    NSArray *sources = CFBridgingRelease(TISCreateInputSourceList((__bridge CFDictionaryRef)mine, true));
    int enabled = 0;
    for (id source in sources) {
        TISInputSourceRef s = (__bridge TISInputSourceRef)source;
        if (TISGetInputSourceProperty(s, kTISPropertyInputSourceIsEnableCapable) != kCFBooleanTrue) continue;
        status = TISEnableInputSource(s);
        printf("%s: %d\n", [(__bridge NSString *)TISGetInputSourceProperty(s, kTISPropertyInputSourceID) UTF8String],
               (int)status);
        if (status) return 1;
        enabled++;
    }
    return enabled ? 0 : 1;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc > 1 && !strcmp(argv[1], "--install")) return install();
        // A model process that dies must not take the input method with it.
        signal(SIGPIPE, SIG_IGN);
        [NSApplication sharedApplication];
        if (!open_engine()) {
            NSLog(@"Kotoha: cannot read kotoha.dict");
            return 1;
        }
        NSBundle *bundle = NSBundle.mainBundle;
        static IMKServer *server __attribute__((unused));
        server = [[IMKServer alloc] initWithName:[bundle objectForInfoDictionaryKey:@"InputMethodConnectionName"]
                                bundleIdentifier:bundle.bundleIdentifier];
        [NSApp run];
    }
    return 0;
}
