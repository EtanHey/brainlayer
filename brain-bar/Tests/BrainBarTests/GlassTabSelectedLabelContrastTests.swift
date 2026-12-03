import AppKit
import SwiftUI
import XCTest
@testable import BrainBar

/// The selected tab keeps its label: inside the selected segment, the label's pixels stand out from the pill behind it,
/// in dark and in light, for the range switch and the page tabs. w436 look round 2: the shown control was laid out
/// before the system laid it out, and AppKit then drew the selected segment as a blank pill ("1 h" and "Overview" gone).
@MainActor
final class GlassTabSelectedLabelContrastTests: XCTestCase {
    private struct Strip {
        let name: String
        let labels: [String]
        let size: ControlSize
        let nsSize: NSControl.ControlSize
    }

    private let strips = [
        Strip(name: "range", labels: ["1 h", "3 h", "24 h"], size: .small, nsSize: .small),
        Strip(name: "page tabs", labels: ["Overview", "Backups", "Jobs"], size: .regular, nsSize: .regular),
    ]

    func testSelectedSegmentLabelContrastsWithThePill() throws {
        let inset: CGFloat = 8
        let canvas = NSSize(width: 360, height: 48)
        for strip in strips {
            // The control's size, measured the way the shown one is.
            let twin = GlassTabSegmentedControl(labels: strip.labels)
            twin.configure(labels: strip.labels, selected: 0, accessibilityLabel: strip.name,
                           controlSize: strip.nsSize, capsule: .automatic)
            let size = twin.intrinsicContentSize
            XCTAssertGreaterThan(size.width, 0, strip.name)
            for (suffix, appearance) in NDRenderHarness.appearances {
                let view = GlassTabControl(labels: strip.labels, selected: 0, accessibilityLabel: strip.name,
                                           size: strip.size) { _ in }
                    .fixedSize()
                    .padding(inset)
                    .frame(width: canvas.width, height: canvas.height, alignment: .topLeading)
                    .background(Color(nsColor: .windowBackgroundColor))
                let rep = try NDRenderHarness.host(view, size: canvas, appearance: appearance)
                // The middle of segment 0, where its label sits (segment 0 spans roughly the first third).
                let box = NSRect(x: inset + size.width * 0.08, y: inset + size.height * 0.3,
                                 width: size.width * 0.18, height: size.height * 0.4)
                let ink = Self.inkPixels(in: rep, box: box)
                XCTAssertGreaterThanOrEqual(ink, 6, "\(strip.name) \(suffix): the selected segment shows no label against its pill")
            }
        }
    }

    /// Pixels in `box` (points, top-left origin) whose luminance differs from the box's median by more than 0.2.
    static func inkPixels(in rep: NSBitmapImageRep, box: NSRect) -> Int {
        let scale = CGFloat(rep.pixelsWide) / rep.size.width
        let x0 = Int(box.minX * scale), x1 = Int(box.maxX * scale)
        let y0 = Int(box.minY * scale), y1 = Int(box.maxY * scale)
        var lums: [CGFloat] = []
        for y in y0..<y1 {
            for x in x0..<x1 {
                guard let c = rep.colorAt(x: x, y: y)?.usingColorSpace(.deviceRGB) else { continue }
                lums.append(0.2126 * c.redComponent + 0.7152 * c.greenComponent + 0.0722 * c.blueComponent)
            }
        }
        guard !lums.isEmpty else { return 0 }
        let median = lums.sorted()[lums.count / 2]
        return lums.filter { abs($0 - median) > 0.2 }.count
    }
}
