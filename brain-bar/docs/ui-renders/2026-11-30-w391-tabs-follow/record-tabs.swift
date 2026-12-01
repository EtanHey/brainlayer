// w391 recording driver: records one BrainBar window and plays a slow two-finger swipe Overview→Backups→Jobs and back,
// then a press-and-drag across the page tabs and back. It TAKES THE POINTER (posts real scroll and mouse events): run
// it only on the M1 test Mac, never on the M4 (Etan, 1 Dec 2026). Build: swiftc -O record-tabs.swift -o record-tabs
// Usage: record-tabs <BrainBar pid> <out.mov> [probe]   (probe: print the window and tab positions, move nothing)
// Measure: python3 track-tabs.py <out.mov> <out.csv> 60; python3 summarize-tabs.py <out.csv> <c0,c1,c2 px> 1.0 12.5
import AppKit
import ApplicationServices

let args = CommandLine.arguments
guard args.count > 2, let pid = pid_t(args[1]) else {
    print("usage: record-tabs <BrainBar pid> <out.mov> [probe]")
    exit(64)
}
let out = args[2]
let probeOnly = args.count > 3 && args[3] == "probe"

func bounds(_ info: [String: Any]) -> CGRect? {
    guard let dictionary = info[kCGWindowBounds as String] as? NSDictionary else { return nil }
    return CGRect(dictionaryRepresentation: dictionary as CFDictionary)
}

func windowInfo() -> (id: CGWindowID, bounds: CGRect)? {
    let list = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] ?? []
    let mine = list.filter { ($0[kCGWindowOwnerPID as String] as? Int32) == pid && ($0[kCGWindowLayer as String] as? Int) == 0 }
    let best = mine.max { a, b in
        let ra = bounds(a) ?? .zero
        let rb = bounds(b) ?? .zero
        return ra.width * ra.height < rb.width * rb.height
    }
    guard let w = best, let id = w[kCGWindowNumber as String] as? Int,
          let r = bounds(w) else { return nil }
    return (CGWindowID(id), r)
}

func attr<T>(_ e: AXUIElement, _ name: String) -> T? {
    var v: CFTypeRef?
    guard AXUIElementCopyAttributeValue(e, name as CFString, &v) == .success else { return nil }
    return v as? T
}

func tabs() -> [String: CGRect] {
    var found: [String: CGRect] = [:]
    let app = AXUIElementCreateApplication(pid)
    func walk(_ e: AXUIElement, depth: Int) {
        guard depth < 14 else { return }
        let role: String = attr(e, kAXRoleAttribute) ?? ""
        let title: String = attr(e, kAXTitleAttribute) ?? attr(e, kAXDescriptionAttribute) ?? ""
        if role == "AXRadioButton" || role == "AXButton" || role == "AXTab" {
            for name in ["Overview", "Backups", "Jobs"] where title.hasPrefix(name) {
                var p = CGPoint.zero, s = CGSize.zero
                if let pv: AXValue = attr(e, kAXPositionAttribute) { AXValueGetValue(pv, .cgPoint, &p) }
                if let sv: AXValue = attr(e, kAXSizeAttribute) { AXValueGetValue(sv, .cgSize, &s) }
                if found[name] == nil, s.width > 0 { found[name] = CGRect(origin: p, size: s) }
            }
        }
        let kids: [AXUIElement] = attr(e, kAXChildrenAttribute) ?? []
        for k in kids { walk(k, depth: depth + 1) }
    }
    walk(app, depth: 0)
    return found
}

guard let win = windowInfo() else { print("no window for pid \(pid)"); exit(2) }
NSRunningApplication(processIdentifier: pid)?.activate()
usleep(600_000)
/// The tab capsule, found in the window's own pixels (accessibility gives the SwiftUI picker's placeholder rects).
func capsuleTabs() -> [String: CGRect] {
    let file = FileManager.default.temporaryDirectory.path + "/w391-probe-\(pid).png"
    let p = Process(); p.executableURL = URL(fileURLWithPath: "/usr/sbin/screencapture")
    p.arguments = ["-x", "-o", "-l", String(win.id), file]; try? p.run(); p.waitUntilExit()
    defer { try? FileManager.default.removeItem(atPath: file) }
    guard let rep = NSImageRep(contentsOfFile: file) as? NSBitmapImageRep else { return [:] }
    let scale = CGFloat(rep.pixelsWide) / win.bounds.width
    let y = Int(26 * scale)
    func c(_ x: Int) -> [CGFloat] { let k = rep.colorAt(x: x, y: y)?.usingColorSpace(.sRGB) ?? .black; return [k.redComponent, k.greenComponent, k.blueComponent] }
    let bg = c(rep.pixelsWide - 40)
    let xs = (300..<(rep.pixelsWide - 300)).filter { x in zip(c(x), bg).contains { abs($0 - $1) > 6.0 / 255 } }
    guard let lo = xs.first, let hi = xs.last else { return [:] }
    let minX = win.bounds.minX + CGFloat(lo) / scale, maxX = win.bounds.minX + CGFloat(hi) / scale
    let cy = win.bounds.minY + 26
    print("capsule pt \(minX)...\(maxX)")
    return ["Overview": CGRect(x: minX + 39 - 5, y: cy - 5, width: 10, height: 10), "Jobs": CGRect(x: maxX - 26 - 5, y: cy - 5, width: 10, height: 10)]
}
let tabRects = capsuleTabs()
print("window \(win.id) bounds \(win.bounds) tabs \(tabRects)")
if probeOnly { exit(0) }

let src = CGEventSource(stateID: .hidSystemState)
func post(_ e: CGEvent?) { e?.post(tap: .cghidEventTap) }
func sleep(_ s: Double) { usleep(useconds_t(s * 1_000_000)) }
func scroll(phase: Int64, dx: Int32) {
    let e = CGEvent(scrollWheelEvent2Source: src, units: .pixel, wheelCount: 2, wheel1: 0, wheel2: dx, wheel3: 0)
    e?.setIntegerValueField(.scrollWheelEventIsContinuous, value: 1)
    e?.setIntegerValueField(.scrollWheelEventScrollPhase, value: phase)
    e?.setIntegerValueField(.scrollWheelEventMomentumPhase, value: 0)
    e?.setIntegerValueField(.scrollWheelEventPointDeltaAxis2, value: Int64(dx))
    e?.setDoubleValueField(.scrollWheelEventFixedPtDeltaAxis2, value: Double(dx))
    e?.setIntegerValueField(.scrollWheelEventDeltaAxis2, value: dx > 0 ? 1 : (dx < 0 ? -1 : 0))
    post(e)
}
/// One slow swipe: `pages` page-widths of travel (negative = forward), then a pause, then lift.
func swipe(width: CGFloat, fraction: CGFloat, forward: Bool, seconds: Double) {
    let steps = Int(seconds / 0.016)
    let total = width * fraction
    scroll(phase: 1, dx: 0)
    var moved: CGFloat = 0
    for i in 1...steps {
        let target = total * CGFloat(i) / CGFloat(steps)
        let d = Int32((target - moved).rounded())
        if d != 0 { scroll(phase: 2, dx: forward ? -d : d); moved += CGFloat(d) }
        sleep(0.016)
    }
    sleep(0.15)
    scroll(phase: 4, dx: 0)
}
func mouse(_ type: CGEventType, _ p: CGPoint) {
    post(CGEvent(mouseEventSource: src, mouseType: type, mouseCursorPosition: p, mouseButton: .left))
}

let saved = CGEvent(source: nil)?.location ?? .zero
let b = win.bounds
let rec = Process()
rec.executableURL = URL(fileURLWithPath: "/usr/sbin/screencapture")
rec.arguments = ["-v", "-V", "20", "-k", "-C", "-x", "-R", "\(Int(b.minX)),\(Int(b.minY)),\(Int(b.width)),\(Int(min(b.height, 520)))", out]
try rec.run()
sleep(1.5)
let page = CGPoint(x: b.midX, y: b.minY + 260)
mouse(.mouseMoved, page)
sleep(0.4)
// Slow swipe Overview → Backups → Jobs, then back.
swipe(width: b.width, fraction: 0.62, forward: true, seconds: 1.3); sleep(0.9)
swipe(width: b.width, fraction: 0.62, forward: true, seconds: 1.3); sleep(0.9)
swipe(width: b.width, fraction: 0.62, forward: false, seconds: 1.3); sleep(0.9)
swipe(width: b.width, fraction: 0.62, forward: false, seconds: 1.3); sleep(1.0)
// Press-and-drag on the tabs: from Overview's label across to Jobs, slowly, then let go.
if let from = tabRects["Overview"], let to = tabRects["Jobs"] {
    let start = CGPoint(x: from.midX, y: from.midY)
    let end = CGPoint(x: to.midX, y: to.midY)
    mouse(.mouseMoved, start); sleep(0.3)
    mouse(.leftMouseDown, start); sleep(0.35)
    let steps = 110
    for i in 1...steps {
        let t = CGFloat(i) / CGFloat(steps)
        mouse(.leftMouseDragged, CGPoint(x: start.x + (end.x - start.x) * t, y: start.y)); sleep(0.016)
    }
    sleep(0.5)
    mouse(.leftMouseUp, end); sleep(1.2)
    // And back to Overview.
    mouse(.leftMouseDown, end); sleep(0.3)
    for i in 1...steps {
        let t = CGFloat(i) / CGFloat(steps)
        mouse(.leftMouseDragged, CGPoint(x: end.x + (start.x - end.x) * t, y: start.y)); sleep(0.016)
    }
    sleep(0.4)
    mouse(.leftMouseUp, start)
} else { print("tabs not found by accessibility; no drag") }
rec.waitUntilExit()
mouse(.mouseMoved, saved)
print("recorded \(out) status \(rec.terminationStatus)")
