// Kotoha.app: an input method that macOS runs once per login session.
#ifndef KOTOHA_MAC_APP_H
#define KOTOHA_MAC_APP_H

#import <Cocoa/Cocoa.h>
#import <InputMethodKit/InputMethodKit.h>

#include "settings.h"

// One per text field. Everything runs on the main thread.
@interface KotohaController : IMKInputController
// The session's current state, valid until the session is used again.
- (const KtView *)view;
- (void)pick:(int)row;
// Reacts to a model reply.
- (void)poll;
@end

extern KtEngine *engine;
extern Settings settings;
// The controller that received the last key, and owns the window.
extern __weak KotohaController *front;

// ~/Library/Application Support/Kotoha
NSString *support_folder(void);

// Shows the front controller's candidates under or above `line`, in screen
// coordinates, or hides the window when there are none.
void window_show(NSRect line, NSInteger level);
void window_hide(void);

#endif
