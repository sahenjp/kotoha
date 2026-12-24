// The candidate window. Layout and drawing live in panel/.
#import "app.h"

#import <QuartzCore/QuartzCore.h>

@interface CandidateView : NSView
@end

static NSPanel *window;
static PanelMotion motion;
static NSTimer *frames;
static CFTimeInterval last_frame;
static int shown_total;

static PanelStyle style(void) {
    NSArray *names = @[ NSAppearanceNameAqua, NSAppearanceNameDarkAqua ];
    NSString *match = [NSApp.effectiveAppearance bestMatchFromAppearancesWithNames:names];
    return settings_style(&settings, [match isEqualToString:NSAppearanceNameDarkAqua]);
}

@implementation CandidateView

- (BOOL)isFlipped {
    return YES;
}

- (BOOL)acceptsFirstMouse:(NSEvent *)event {
    return YES;
}

- (void)drawRect:(NSRect)dirty {
    PanelStyle s = style();
    const KtView *v = front.view;
    if (panel_wanted(v, &s)) panel_draw(NSGraphicsContext.currentContext.CGContext, v, &s, &motion);
}

- (void)mouseDown:(NSEvent *)event {
    PanelStyle s = style();
    const KtView *v = front.view;
    NSPoint at = [self convertPoint:event.locationInWindow fromView:nil];
    int row = panel_wanted(v, &s) ? panel_row_at(v, &s, at.x, at.y) : -1;
    if (row >= 0) [front pick:row];
}

@end

static void create(void) {
    window = [[NSPanel alloc] initWithContentRect:NSMakeRect(0, 0, 1, 1)
                                        styleMask:NSWindowStyleMaskBorderless | NSWindowStyleMaskNonactivatingPanel
                                          backing:NSBackingStoreBuffered
                                            defer:NO];
    window.opaque = NO;
    window.backgroundColor = NSColor.clearColor;
    window.hasShadow = NO;
    window.hidesOnDeactivate = NO;
    window.releasedWhenClosed = NO;
    window.animationBehavior = NSWindowAnimationBehaviorNone;
    window.collectionBehavior = NSWindowCollectionBehaviorCanJoinAllSpaces | NSWindowCollectionBehaviorFullScreenAuxiliary |
                                NSWindowCollectionBehaviorStationary | NSWindowCollectionBehaviorIgnoresCycle;
    window.contentView = [CandidateView new];
}

static void stop(void) {
    [frames invalidate];
    frames = nil;
}

static void step(double dt) {
    bool moving = panel_motion_step(&motion, dt);
    window.contentView.needsDisplay = YES;
    if (!moving) return stop();
    if (frames) return;
    last_frame = CACurrentMediaTime();
    frames = [NSTimer timerWithTimeInterval:1.0 / 120
                                    repeats:YES
                                      block:^(NSTimer *timer) {
                                          CFTimeInterval now = CACurrentMediaTime();
                                          double passed = now - last_frame;
                                          last_frame = now;
                                          step(passed);
                                      }];
    [NSRunLoop.mainRunLoop addTimer:frames forMode:NSRunLoopCommonModes];
}

void window_hide(void) {
    stop();
    motion = (PanelMotion){0};
    [window orderOut:nil];
}

void window_show(NSRect line, NSInteger level) {
    PanelStyle s = style();
    const KtView *v = front.view;
    if (!panel_wanted(v, &s)) return window_hide();
    if (!window) create();

    NSScreen *screen = NSScreen.mainScreen;
    for (NSScreen *each in NSScreen.screens)
        if (NSPointInRect(line.origin, each.frame)) screen = each;
    NSRect room = screen.visibleFrame;
    int w, h;
    panel_measure(v, &s, &w, &h);
    double x = NSMinX(line) - PANEL_MARGIN, y = NSMinY(line) - h;
    // Flip above the line when there is no room below it.
    if (y < NSMinY(room) && NSMaxY(line) + h <= NSMaxY(room)) y = NSMaxY(line);
    x = fmax(fmin(x, NSMaxX(room) - w), NSMinX(room) - PANEL_MARGIN);

    if (v->total != shown_total && v->offset == 0 && v->pick <= 0) motion.live = false;
    shown_total = v->total;
    panel_motion_aim(&motion, v, s.motion);
    if (!frames) step(1.0 / 120);
    window.level = MAX(level + 1, NSPopUpMenuWindowLevel);
    [window setFrame:NSMakeRect(x, y, w, h) display:YES];
    [window orderFrontRegardless];
}
