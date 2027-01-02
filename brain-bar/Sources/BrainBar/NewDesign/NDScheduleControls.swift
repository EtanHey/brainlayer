import SwiftUI

private typealias Say = BrainBarMenuPresenter.SurfaceSay

enum NDScheduleText {
    static let weekdays = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    static let unknown = "—"

    static func saved(_ job: BrainBarScheduleJob) -> String {
        if job.isResident { return "Always running" }
        let cadence = job.time.flatMap { time -> String? in
            switch job.cadence {
            case "daily": return "Daily at \(time.wireValue)"
            case "weekly":
                guard let day = job.weekday, (1...7).contains(day) else { return nil }
                return "\(weekdays[day - 1]) \(time.wireValue)"
            default: return nil
            }
        }
        let status = switch job.enabled {
        case true?: "On"
        case false?: "Off"
        case nil: "Schedule unknown"
        }
        return [status, cadence].compactMap { $0 }.joined(separator: " · ")
    }

    static func nextRun(_ row: BrainBarScheduleModel.Row, now: Date, timeZone: TimeZone) -> String {
        if row.isSaving { return unknown }
        if row.job.enabled == false { return "Off" }
        guard let next = row.nextRun else { return unknown }
        if row.job.isWeekly {
            let format = DateFormatter()
            format.locale = Locale(identifier: "en_US_POSIX")
            format.calendar = Calendar(identifier: .gregorian)
            format.timeZone = timeZone
            format.dateFormat = "EEE d MMM"
            return format.string(from: next)
        }
        return Say.inAge(NDFormat.ageText(max(0, next.timeIntervalSince(now))))
    }

    static func legacy(_ job: BrainBarLegacySchedule) -> String {
        if job.enabled == false {
            return job.time.map { "Off · Daily at \($0.wireValue)" } ?? "Off"
        }
        guard job.enabled == true, let time = job.time else { return "Schedule unknown" }
        return "On · Daily at \(time.wireValue)"
    }
}

/// An editor belongs to the row whose saved schedule it displays.
struct NDScheduleRowDetails: View {
    let model: BrainBarScheduleModel
    let row: BrainBarScheduleModel.Row
    var purpose: String?
    var safeguard: BrainBarScheduleSafeguard?

    private static let clock: Calendar = {
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = .gmt
        return calendar
    }()

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 12) {
                VStack(alignment: .leading, spacing: 2) {
                    if let purpose {
                        Text(purpose).font(NDType.caption).foregroundStyle(ND.t2)
                    }
                    Text(NDScheduleText.saved(row.job))
                        .font(NDType.caption).foregroundStyle(ND.t2)
                }
                Spacer(minLength: 12)
                if row.showsControls, let time = row.time, let enabled = row.enabled {
                    controls(time: time, enabled: enabled)
                }
            }
            if let reason = row.error ?? row.readOnlyReason {
                NDScheduleNote(reason: reason, isError: row.error != nil)
            }
            if row.job.executionState == "delayed" {
                NDScheduleNote(reason: "Run delayed")
            }
            if let safeguard {
                let seconds = safeguard.intervalSeconds
                let interval = seconds.isMultiple(of: 60) ? "\(seconds / 60) minutes" : "\(seconds) seconds"
                NDScheduleNote(reason: Say.scheduleSafetyCheck(every: interval))
                    .help(BrainBarScheduleModel.reason(safeguard.reason, fallback: ""))
            }
        }
        .padding(.bottom, 6)
    }

    private func controls(time: BrainBarScheduleTime, enabled: Bool) -> some View {
        HStack(spacing: 8) {
            if let day = row.weekday {
                Picker("\(row.job.title) weekday", selection: Binding(
                    get: { model.row(id: row.id)?.weekday ?? day },
                    set: { model.setWeekday(id: row.id, weekday: $0) }
                )) {
                    ForEach(NDScheduleText.weekdays.indices, id: \.self) { index in
                        Text(NDScheduleText.weekdays[index]).tag(index + 1)
                    }
                }
                .labelsHidden()
                .fixedSize()
                .disabled(row.isSaving)
            }
            DatePicker("\(row.job.title) time", selection: timeSelection(time), displayedComponents: .hourAndMinute)
                .labelsHidden()
                .datePickerStyle(.stepperField)
                .environment(\.calendar, Self.clock)
                .environment(\.timeZone, Self.clock.timeZone)
                .fixedSize()
                .disabled(row.isSaving)
            Toggle("\(row.job.title) on", isOn: Binding(
                get: { model.row(id: row.id)?.enabled ?? enabled },
                set: { model.setEnabled(id: row.id, enabled: $0) }
            ))
            .labelsHidden()
            .toggleStyle(.switch)
            .tint(ND.switchOn)
            .disabled(row.isSaving)
            Button {
                model.save(id: row.id)
            } label: {
                Text(row.isSaving ? "Saving…" : "Save")
                    .frame(minWidth: 51)
            }
            .buttonStyle(.bordered)
            .accessibilityLabel(row.isSaving ? "Saving \(row.job.title)" : "Save \(row.job.title)")
            .disabled(!row.canSave)
        }
        .controlSize(.small)
    }

    private func timeSelection(_ time: BrainBarScheduleTime) -> Binding<Date> {
        // A fixed UTC day lets the picker edit wall-clock times even during a local daylight-saving gap.
        Binding(
            get: {
                let current = model.row(id: row.id)?.time ?? time
                return Date(timeIntervalSince1970: Double(current.hour * 3600 + current.minute * 60))
            },
            set: { date in
                let time = Self.clock.dateComponents([.hour, .minute], from: date)
                if let hour = time.hour, let minute = time.minute {
                    model.editTime(id: row.id, time: .init(hour: hour, minute: minute))
                }
            }
        )
    }
}

struct NDScheduleNote: View {
    let reason: String
    var isError = false

    var body: some View {
        Text(reason).font(NDType.caption).foregroundStyle(isError ? ND.redText : ND.t2)
            .fixedSize(horizontal: false, vertical: true)
            .frame(maxWidth: .infinity, alignment: .leading)
    }
}

struct NDScheduleStatus: View {
    let model: BrainBarScheduleModel
    let capture: BrainBarMenuCapture

    var body: some View {
        if let error = model.listError {
            NDScheduleNote(reason: error, isError: true).padding(.top, 6)
        } else if let legacy = model.legacy {
            VStack(alignment: .leading, spacing: 4) {
                Text("Legacy schedule").font(NDType.bodyStrong).foregroundStyle(ND.t1)
                ForEach(legacy) { job in
                    let next = job.enabled == true ? job.nextRun : nil
                    Text([NDScheduleText.legacy(job), next.map { Say.nextRunAt(NDR1.hhmm($0, capture)) }]
                        .compactMap { $0 }.joined(separator: " · "))
                        .font(NDType.caption).foregroundStyle(ND.t2)
                    if !job.reason.isEmpty {
                        NDScheduleNote(reason: BrainBarScheduleModel.reason(job.reason, fallback: ""))
                    }
                }
                NDScheduleNote(reason: Say.legacyScheduleUpdate)
            }
            .padding(.top, 6)
        }
    }
}
