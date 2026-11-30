import AppKit
import XCTest
@testable import BrainBar

@MainActor
final class BrainBarPageTabGeometryTests: XCTestCase {
    func testRestingSelectionFitsItsSlotAndAlignsWithTheContainer() throws {
        for page in NDPage.allCases {
            let bar = makeBar(page)
            let geometry = bar.layout
            let slot = geometry.slots[bar.pager.selection]
            let pill = geometry.selection
            let insets = [pill.minX - slot.minX, slot.maxX - pill.maxX,
                          pill.minY - geometry.container.minY, geometry.container.maxY - pill.maxY]
            let radius = GlassTabBar.Layout.capsuleRadius(pill)
            let containerRadius = GlassTabBar.Layout.capsuleRadius(geometry.container)
            let first = try XCTUnwrap(geometry.slots.first)
            let last = try XCTUnwrap(geometry.slots.last)
            let leadingGap = first.midX - bar.metrics.intrinsicLabelWidth(try XCTUnwrap(bar.tabs.first)) / 2 - geometry.container.minX
            let trailingGap = geometry.container.maxX - last.midX - bar.metrics.intrinsicLabelWidth(try XCTUnwrap(bar.tabs.last)) / 2

            print("[tab-geometry] \(page.title) container=\(geometry.container) pill=\(pill)"
                  + " inset L/R/T/B=\(insets) label gaps L/R=\([leadingGap, trailingGap])"
                  + " radii container/pill=\([containerRadius, radius])")
            // Horizontally the selected segment meets the container at the outer tabs;
            // its interior edges are measured against the selected slot.
            for horizontalOrTop in insets.dropLast() {
                XCTAssertEqual(horizontalOrTop, insets[3], accuracy: 0.5, page.title)
            }
            if page == NDPage.allCases.first {
                XCTAssertEqual(pill.minX - geometry.container.minX, insets[2], accuracy: 0.5, page.title)
            }
            if page == NDPage.allCases.last {
                XCTAssertEqual(geometry.container.maxX - pill.maxX, insets[2], accuracy: 0.5, page.title)
            }
            XCTAssertEqual(leadingGap, trailingGap, accuracy: 0.5, page.title)
            XCTAssertEqual(radius, containerRadius - insets[2], accuracy: 0.5, page.title)
        }
    }

    func testTheSelectedSurfaceDoesNotPaintOverASecondBackground() {
        for page in NDPage.allCases {
            let geometry = makeBar(page).layout
            let center = CGPoint(x: geometry.selection.midX, y: geometry.selection.midY)
            let backgrounds = geometry.backgroundFrames.filter { $0.contains(center) }
            print("[tab-material] \(page.title) backgrounds at selection center=\(backgrounds.count) frames=\(backgrounds)")
            XCTAssertEqual(backgrounds.count, 1, "\(page.title): background coverage at the selection center")
        }
    }

    private func makeBar(_ page: NDPage) -> GlassTabBar {
        let store = NDStore(fixture: BrainBarDesignFixture.inputs(.calm), page: page)
        return NDPageTabs(store: store).bar
    }
}
