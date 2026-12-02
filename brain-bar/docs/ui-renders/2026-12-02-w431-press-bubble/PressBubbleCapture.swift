// Standalone macOS 26+ capture fixture. Compile alongside GlassTabPager.swift on the M1.
import AppKit
import ApplicationServices
import SwiftUI

@MainActor
final class Capture: NSObject, NSApplicationDelegate, NSToolbarDelegate {
    let pager = GlassTabPager(count: 3, selection: 1)
    let tabs = ["Overview", "Backups", "Jobs"].map { GlassTab(title: $0, spokenLabel: $0) }
    let itemID = NSToolbarItem.Identifier("PressBubbleCapture.tabs")
    let window = NSWindow(contentRect: NSRect(x: 400, y: 550, width: 680, height: 240),
                          styleMask: [.titled, .closable, .fullSizeContentView], backing: .buffered, defer: false)
    let ownCapsule = CommandLine.arguments.contains("--own-capsule")
    let output = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)

    func applicationDidFinishLaunching(_ notification: Notification) {
        window.titleVisibility = .hidden
        window.titlebarAppearsTransparent = true
        window.toolbarStyle = .unified
        window.appearance = NSAppearance(named: .darkAqua)
        let background = NSColor(srgbRed: 0.13, green: 0.13, blue: 0.14, alpha: 1)
        window.backgroundColor = background
        window.hasShadow = false
        window.isReleasedWhenClosed = false
        if let screen = NSScreen.screens.first {
            let visible = screen.visibleFrame
            window.setFrameTopLeftPoint(NSPoint(x: visible.minX + 32, y: visible.maxY - 72))
        }
        let content = ZStack {
            GlassTabPagerClock(pager: pager)
            if ownCapsule { segments(.automatic) }
        }
        window.contentView = NSHostingView(rootView: content.frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(Color(nsColor: background).ignoresSafeArea()))
        if !ownCapsule {
            let toolbar = NSToolbar(identifier: "PressBubbleCapture")
            toolbar.delegate = self
            toolbar.centeredItemIdentifiers = [itemID]
            toolbar.displayMode = .iconOnly
            window.toolbar = toolbar
            window.toolbarStyle = .unified
        }
        window.titlebarSeparatorStyle = .none
        window.orderFrontRegardless()
        NSApp.activate()
        window.makeKeyAndOrderFront(nil)
        after(1) { self.prepare() }
    }

    func segments(_ capsule: GlassTabCapsule) -> some View {
        GlassTabSegments(pager: pager, tabs: tabs, accessibilityLabel: "Pages", capsule: capsule).fixedSize()
    }

    func toolbarDefaultItemIdentifiers(_ toolbar: NSToolbar) -> [NSToolbarItem.Identifier] {
        [.flexibleSpace, itemID, .flexibleSpace]
    }

    func toolbarAllowedItemIdentifiers(_ toolbar: NSToolbar) -> [NSToolbarItem.Identifier] {
        toolbarDefaultItemIdentifiers(toolbar)
    }

    func toolbar(_ toolbar: NSToolbar, itemForItemIdentifier id: NSToolbarItem.Identifier,
                 willBeInsertedIntoToolbar flag: Bool) -> NSToolbarItem? {
        guard id == itemID else { return nil }
        let item = NSToolbarItem(itemIdentifier: id)
        item.label = "Pages"
        item.view = NSHostingView(rootView: segments(.system))
        return item
    }

    func findTabs(in view: NSView) -> GlassTabSegmentsView? {
        (view as? GlassTabSegmentsView) ?? view.subviews.lazy.compactMap { self.findTabs(in: $0) }.first
    }

    func after(_ delay: Double, _ run: @escaping @MainActor @Sendable () -> Void) {
        DispatchQueue.main.asyncAfter(deadline: .now() + delay, execute: run)
    }

    func prepare() {
        window.contentView?.superview?.layoutSubtreeIfNeeded()
        let view = window.contentView?.superview.flatMap { findTabs(in: $0) }
        guard let screen = NSScreen.screens.first, let view, view.drawsGlass, view.geometry.segments.count == 3 else {
            print("Capture layout failed. Window visible=\(window.isVisible) key=\(window.isKeyWindow)"
                  + " tabs=\(view != nil) glass=\(view?.drawsGlass ?? false) segments=\(view?.geometry.segments.count ?? 0)")
            window.close()
            exit(2)
        }
        let display = screen.frame
        let shape = view.hostedCapsule ?? view.control
        let bezel = view.hostedCapsule != nil ? shape.bounds : GlassTabSegmentsView.bezel(of: view.control)
        let bounds = window.convertToScreen(shape.convert(bezel, to: nil))
        let scale = screen.backingScaleFactor
        // Keep the 1.6.17 comparison at its original native-pixel scale.
        let width = 488, height = 120
        let cropX = Int(((bounds.midX - display.minX) * scale - Double(width) / 2).rounded(.down)) & ~1
        let centredY = Int(((display.maxY - bounds.midY) * scale - Double(height) / 2).rounded(.down)) & ~1
        // The toolbar sits high in the fixture. Start below its top edge and keep the native scale.
        let insideTop = (Int(((display.maxY - window.frame.maxY) * scale).rounded(.up)) + 5) & ~1
        let cropY = max(centredY, insideTop)
        let cropBounds = NSRect(x: display.minX + CGFloat(cropX) / scale,
                                y: display.maxY - CGFloat(cropY + height) / scale,
                                width: CGFloat(width) / scale, height: CGFloat(height) / scale)
        let lensExtent = bounds.insetBy(dx: 0, dy: -bounds.height * 0.10)
        guard display.contains(cropBounds), window.frame.contains(cropBounds),
              cropBounds.insetBy(dx: 0, dy: 1 / scale).contains(lensExtent) else {
            print("Capture crop does not fit the fixture and both lens edges: \(cropBounds), lens: \(lensExtent)")
            window.close()
            exit(2)
        }
        let crop = "\(cropX):\(cropY):\(width):\(height)"
        let point: (Double) -> CGPoint = { progress in
            let local = NSPoint(x: view.geometry.centre(forProgress: progress), y: view.control.bounds.midY)
            let screenPoint = self.window.convertPoint(toScreen: view.control.convert(local, to: nil))
            return CGPoint(x: screenPoint.x, y: display.maxY - screenPoint.y)
        }
        let from = point(1), to = point(2)
        print("crop=\(crop) bezel=\(bounds) scale=\(scale) key=\(window.isKeyWindow)")
        print("points=\(from.x):\(from.y):\(to.x):\(to.y)")
        fflush(stdout)
        waitForRecording(view: view, deadline: CACurrentMediaTime() + 15)
    }

    func waitForRecording(view: GlassTabSegmentsView, deadline: Double) {
        if FileManager.default.fileExists(atPath: output.appendingPathComponent("start").path) {
            observe(view: view)
        } else if CACurrentMediaTime() < deadline {
            after(0.05) { self.waitForRecording(view: view, deadline: deadline) }
        } else {
            window.close()
            exit(3)
        }
    }

    func observe(view: GlassTabSegmentsView) {
        after(1.75) {
            print("held=\(view.isPressed) indicator=\(view.indicatorFrame)")
            if let lens = view.pressLens {
                print("pressLens=\(lens.convert(lens.bounds, to: nil)) host=\(String(describing: lens.superview))")
            }
            var ancestor = view.glassIndicator
            while let current = ancestor {
                print("\(type(of: current)) windowBounds=\(current.convert(current.bounds, to: nil))"
                      + " clips=\(current.clipsToBounds) masks=\(current.layer?.masksToBounds ?? false)")
                ancestor = current.superview
            }
        }
        after(4.35) {
            print("released=\(!view.isPressed) selection=\(self.pager.selection) indicator=\(view.indicatorFrame)")
            fflush(stdout)
        }
        after(5.4) {
            self.window.close()
            exit(0)
        }
    }
}

@main
enum PressBubbleCapture {
    @MainActor static func main() {
        guard CommandLine.arguments.count >= 2 else { exit(64) }
        if CommandLine.arguments[1] == "--drive" {
            drivePointer()
            return
        }
        let app = NSApplication.shared
        app.setActivationPolicy(.regular)
        let delegate = Capture()
        app.delegate = delegate
        withExtendedLifetime(delegate) { app.run() }
    }

    static func drivePointer() {
        let coords = CommandLine.arguments.dropFirst(2).compactMap(Double.init)
        guard coords.count == 4 else { exit(64) }
        let from = CGPoint(x: coords[0], y: coords[1])
        let to = CGPoint(x: coords[2], y: coords[3])
        let source = CGEventSource(stateID: .hidSystemState)
        func mouse(_ type: CGEventType, _ point: CGPoint) {
            CGEvent(mouseEventSource: source, mouseType: type, mouseCursorPosition: point, mouseButton: .left)?
                .post(tap: .cghidEventTap)
        }
        let saved = CGEvent(source: nil)?.location
        defer { if let saved { mouse(.mouseMoved, saved) } }
        Thread.sleep(forTimeInterval: 0.65)
        mouse(.mouseMoved, from)
        Thread.sleep(forTimeInterval: 0.40)
        mouse(.leftMouseDown, from)
        Thread.sleep(forTimeInterval: 0.95)
        for step in 1...72 {
            let fraction = Double(step) / 72
            mouse(.leftMouseDragged, CGPoint(x: from.x + (to.x - from.x) * fraction, y: from.y))
            Thread.sleep(forTimeInterval: 1.2 / 72)
        }
        Thread.sleep(forTimeInterval: 0.3)
        mouse(.leftMouseUp, to)
        Thread.sleep(forTimeInterval: 1.65)
    }
}
