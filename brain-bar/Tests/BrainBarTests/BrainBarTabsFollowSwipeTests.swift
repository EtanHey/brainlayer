import AppKit
import Combine
import SwiftUI
import XCTest
@testable import BrainBar

/// w391: the page tabs' selection follows the swipe, frame by frame. Etan, 30 Nov 2026, on the installed 1.6.17: "BrainBar
/// tabs do not update until the next page locks in; the selection jumps at the end." The QA judge measured the jump at the
/// page's halfway point (14.6 → 14.7 s), and a press-and-drag on the tabs moved only the system's lens while the pages
/// waited for the release. These tests use only what main already had (the window's `NDPageTabs`, its store's pager, the
/// system control it hosts), so on main they fail on behaviour, not on a missing name.
@MainActor
final class BrainBarTabsFollowSwipeTests: XCTestCase {

    /// VoiceOver hears the selection when the user commits to a tab, never per frame: mid-swipe past halfway the
    /// picker still reads the tab the swipe started on, and the release's pick right after. On main it read the
    /// control's tab, which changed at the halfway point.
    func testVoiceOverHearsTheSelectionOnCommitNotEachFrame() {
        let pager = GlassTabPager(count: 3)
        pager.isLive = { true }
        let tabs = ["Overview", "Backups", "Jobs"].map { GlassTab(title: $0, spokenLabel: $0) }
        let bar = GlassTabSegments(pager: pager, tabs: tabs, accessibilityLabel: "Pages")
        pager.grab(at: 0)
        for (step, position) in [0.2, 0.45, 0.55, 0.7].enumerated() {
            pager.drag(to: position, at: Double(step + 1) * 0.016)
            XCTAssertEqual(bar.accessibilitySelection.wrappedValue, 0, "p \(position): still Overview to VoiceOver")
        }
        pager.release(at: 0.3)
        XCTAssertEqual(pager.selection, 1)
        XCTAssertEqual(bar.accessibilitySelection.wrappedValue, 1, "the release commits Backups")
    }

    /// The tabs in a window that is never ordered in (no pointer, nothing brought to the front): the system lays the
    /// segments out for a window.
    static func windowed<V: View>(_ view: V) -> (NSWindow, NSView) {
        let host = NSHostingView(rootView: view)
        let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 360, height: 80), styleMask: [.titled],
                              backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.contentView = host
        host.layoutSubtreeIfNeeded()
        return (window, host)
    }
}
