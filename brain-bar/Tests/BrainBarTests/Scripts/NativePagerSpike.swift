// Compile as a standalone fixture. It never creates or orders a window.
import AppKit
import SwiftUI

@MainActor
private final class Selection: ObservableObject {
    @Published var index = 0
}

private struct Segments: View {
    @ObservedObject var selection: Selection
    var titles: [String]

    var body: some View {
        Picker("Pages", selection: $selection.index) {
            ForEach(titles.indices, id: \.self) { index in Text(titles[index]).tag(index) }
        }
        .pickerStyle(.segmented)
        .labelsHidden()
        .fixedSize()
    }
}

private final class Backdrop: NSView {
    override func draw(_ dirtyRect: NSRect) {
        // A flat background for pixel measurements of the track and selected bezel.
        let dark = effectiveAppearance.bestMatch(from: [.aqua, .darkAqua]) == .darkAqua
        NSColor(srgbRed: dark ? 0.13 : 0.87, green: dark ? 0.13 : 0.87, blue: dark ? 0.13 : 0.87, alpha: 1).setFill()
        dirtyRect.fill()
    }
}

@main
@MainActor
private enum NativePagerSpike {
    static let titles = ["Overview", "Backups", "Jobs"]
    static let size = NSSize(width: 288, height: 64)
    static let samples: [(name: String, position: Double)] = [
        ("rest-0", 0), ("drag-025", 0.25), ("drag-049", 0.49), ("drag-051", 0.51),
        ("rest-1", 1), ("rest-2", 2)
    ]

    static func main() throws {
        let output = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        NSApplication.shared.setActivationPolicy(.prohibited)
        for (name, appearance) in [("dark", NSAppearance.Name.darkAqua), ("light", .aqua)] {
            let selection = Selection()
            let picker = Segments(selection: selection, titles: titles)
            try probeSwiftUI(picker, name: "swiftui-plain-\(name)", selection: selection, appearance: appearance, output: output)
            if #available(macOS 26.0, *) {
                try probeSwiftUI(GlassEffectContainer { picker },
                                 name: "swiftui-container-\(name)", selection: selection, appearance: appearance, output: output)
                try probeSwiftUI(GlassEffectContainer { picker.glassEffect(.regular, in: .capsule) },
                                 name: "swiftui-glass-\(name)", selection: selection, appearance: appearance, output: output)
            }
            try probeAppKit(.automatic, name: "appkit-automatic-\(name)", appearance: appearance, output: output)
            try probeAppKit(.capsule, name: "appkit-capsule-\(name)", appearance: appearance, output: output)
            if #available(macOS 27.0, *) {
                try probeAppKit(.automatic, name: "appkit-tabs-\(name)", appearance: appearance, output: output) { $0.role = .tabs }
            }
        }
    }

    static func probeSwiftUI<V: View>(_ view: V, name: String, selection: Selection,
                                      appearance: NSAppearance.Name, output: URL) throws {
        selection.index = 0
        let host = NSHostingView(rootView: view)
        host.appearance = NSAppearance(named: appearance)
        let backdrop = mount(host, size: host.fittingSize, appearance: appearance)
        for (sample, position) in samples {
            // These are samples from a gesture owned by the page. The only public
            // control input is the discrete tag, including while that gesture is active.
            selection.index = Int(position.rounded())
            try capture(backdrop, name: "\(name)-\(sample)", output: output)
            print("\(name) \(sample) progress=\(position) binding=\(selection.index) control=\(host.frame)")
        }
    }

    static func probeAppKit(_ style: NSSegmentedControl.Style, name: String,
                            appearance: NSAppearance.Name, output: URL,
                            configure: (NSSegmentedControl) -> Void = { _ in }) throws {
        let control = NSSegmentedControl(labels: titles, trackingMode: .selectOne, target: nil, action: nil)
        control.segmentStyle = style
        if #available(macOS 26.0, *), style == .capsule {
            control.borderShape = .capsule
        }
        configure(control)
        control.appearance = NSAppearance(named: appearance)
        let backdrop = mount(control, size: control.intrinsicContentSize, appearance: appearance)
        for (sample, position) in samples {
            control.selectedSegment = Int(position.rounded())
            precondition(control.isSelected(forSegment: control.selectedSegment))
            try capture(backdrop, name: "\(name)-\(sample)", output: output)
            print("\(name) \(sample) progress=\(position) selectedSegment=\(control.selectedSegment) control=\(control.frame)")
        }
        control.selectedSegment = 0
        control.isHighlighted = true
        try capture(backdrop, name: "\(name)-highlighted", output: output)
        print("\(name) isHighlighted=\(control.isHighlighted) cell=\(control.cell?.isHighlighted.description ?? "nil")")
    }

    static func mount(_ view: NSView, size control: NSSize, appearance: NSAppearance.Name) -> NSView {
        precondition(control.width > 0 && control.height > 0)
        let backdrop = Backdrop(frame: NSRect(origin: .zero, size: size))
        backdrop.appearance = NSAppearance(named: appearance)
        view.frame = NSRect(x: ((size.width - control.width) / 2 * 2).rounded() / 2,
                            y: ((size.height - control.height) / 2 * 2).rounded() / 2,
                            width: control.width, height: control.height)
        backdrop.addSubview(view)
        return backdrop
    }

    static func capture(_ view: NSView, name: String, output: URL) throws {
        view.layoutSubtreeIfNeeded()
        RunLoop.current.run(until: Date(timeIntervalSinceNow: 0.12))
        view.layoutSubtreeIfNeeded()
        guard let bitmap = NSBitmapImageRep(bitmapDataPlanes: nil,
                                             pixelsWide: Int(2 * size.width), pixelsHigh: Int(2 * size.height),
                                             bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
                                             colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0) else {
            throw CocoaError(.coderInvalidValue)
        }
        bitmap.size = size
        view.cacheDisplay(in: view.bounds, to: bitmap)
        guard let png = bitmap.representation(using: .png, properties: [:]) else {
            throw CocoaError(.coderInvalidValue)
        }
        try png.write(to: output.appending(path: name + ".png"))
    }
}
