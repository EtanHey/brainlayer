import SwiftUI

private typealias Say = BrainBarMenuPresenter.SurfaceSay

extension BrainBarScheduleModel.Row {
    func nextRunText(now: Date) -> String {
        if !enabled { return "Off" }
        guard let nextRun else { return NDModel.Number.unknown.value }
        return Say.inAge(NDFormat.ageText(max(0, nextRun.timeIntervalSince(now))))
    }
}

struct NDScheduleTimeControl: View {
    let model: BrainBarScheduleModel
    let row: BrainBarScheduleModel.Row
    static let column: CGFloat = 182

    private static let clock: Calendar = {
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = .gmt
        return calendar
    }()

    var body: some View {
        HStack(spacing: 8) {
            if row.isSaving {
                HStack(spacing: 4) {
                    ProgressView()
                        .controlSize(.mini)
                        .accessibilityHidden(true)
                    Text("Saving…").font(NDType.caption).foregroundStyle(ND.t2)
                }
                .fixedSize()
            }
            Spacer(minLength: 0)
            if let time = row.time {
                DatePicker("Backup time, \(row.job.title)", selection: selection(time), displayedComponents: .hourAndMinute)
                    .labelsHidden()
                    .datePickerStyle(.stepperField)
                    .environment(\.calendar, Self.clock)
                    .environment(\.timeZone, Self.clock.timeZone)
                    .controlSize(.small)
                    .fixedSize()
                    .disabled(row.isWriting)
            }
        }
        .frame(width: Self.column)
    }

    private func selection(_ time: BrainBarScheduleTime) -> Binding<Date> {
        // A DatePicker needs a date. Use a fixed UTC day so a local DST gap can't change the hour being edited.
        Binding(
            get: {
                let current = model.row(id: row.id)?.time ?? time
                return Date(timeIntervalSince1970: Double(current.hour * 3600 + current.minute * 60))
            },
            set: {
                let components = Self.clock.dateComponents([.hour, .minute], from: $0)
                if let hour = components.hour, let minute = components.minute {
                    model.editTime(id: row.id, time: .init(hour: hour, minute: minute))
                }
            }
        )
    }
}

struct NDScheduleToggle: View {
    let model: BrainBarScheduleModel
    let row: BrainBarScheduleModel.Row

    var body: some View {
        Toggle("Backup on, \(row.job.title)", isOn: Binding(
            get: { model.row(id: row.id)?.enabled ?? row.enabled },
            set: { model.setEnabled(id: row.id, enabled: $0) }
        ))
        .labelsHidden()
        .toggleStyle(.switch)
        .controlSize(.small)
        .tint(ND.switchOn)
        .help(row.enabled ? Say.turnOff(row.job.title) : Say.turnOn(row.job.title))
        .disabled(row.isWriting)
    }
}

struct NDScheduleNote: View {
    let reason: String
    var isError = false

    var body: some View {
        Text(reason).font(NDType.caption).foregroundStyle(isError ? ND.redText : ND.t2)
            .fixedSize(horizontal: false, vertical: true)
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.bottom, 4)
    }
}

/// A schedule with no history lane of its own, such as the consolidated maintenance calendar.
struct NDScheduleSummaryRow: View {
    let model: BrainBarScheduleModel
    let row: BrainBarScheduleModel.Row
    let capture: BrainBarMenuCapture

    var body: some View {
        let next = row.nextRunText(now: capture.now)
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 8) {
                Text(row.job.title).font(NDType.body).foregroundStyle(ND.t1)
                Spacer(minLength: 0)
                Text(row.enabled ? "Next run \(next)" : next).font(NDType.number).foregroundStyle(ND.t2)
                    .accessibilityLabel("Next run")
                    .accessibilityValue(next)
                    .help(row.nextRun.map { Say.nextRunAt(NDR1.hhmm($0, capture)) } ?? "")
                if row.showsControls {
                    NDScheduleTimeControl(model: model, row: row)
                    NDScheduleToggle(model: model, row: row)
                        .frame(width: NDJobsPage.switchColumn, alignment: .trailing)
                }
            }
            .frame(minHeight: NDGrid.row)
            if let reason = row.error ?? row.readOnlyReason {
                NDScheduleNote(reason: reason, isError: row.error != nil)
            }
        }
    }
}
